"""score.py <work dir> <runs dir> <gate.json> <loads.json> <score|smoke|rerun> : the engine runs of one scoring.

Roles: parent venv <work>/vp, candidate venv <work>/vc (made by mkfarm.sh as copies, byte-compiled; see test.sh).
gate.json "cache_policy" says how compile caches are handled (the two vLLM rows of this family differ here):
  cold         every timed run starts with NEW, EMPTY compile caches (Triton, Inductor, vLLM, CUDA JIT, FlashInfer,
               HOME, XDG, TORCH_HOME), deleted after the run; the score is a cold start. Before the runs, the model
               and the runtime venv are read once into the page cache ("prime"), so the first run does not pay for a
               cold disk. After each run: the cold witness (kernels compiled into the run's own cache) and, for a
               candidate run, a manifest of the candidate venv before and after (nothing may be written into it).
               score: prime, 3 interleaved pairs in ABBA order (cand, parent, parent, cand, cand, parent), then the
                      teacher-forced re-read by the parent (warm cache of its own) of every timed run.  (6 runs + 1)
               smoke: prime, one parent run of the smoke load, teacher-forced re-read.                 (1 run + 1)
  copy_parent  the parent's compile caches persist through the scoring; every candidate run starts from a fresh copy
               of the parent's caches, so both arms run the same tuned kernels (outputs are compared exactly).
               score: warm-ups (parent, cand), correctness passes (parent, cand), 3 ABBA pairs.        (10 runs)
               smoke: a correctness pass and a 1-rep run of the parent.                                 (2 runs)
               With gate "tf_check" (copy_parent rows), one teacher-forced run (tf) follows the plan: the parent engine
               re-reads the candidate's timed runs and ab01_2_parent (smoke: the parent's smoke run).
               rerun: one more candidate run of the scored load (rr_cand), requested by check.py when exactly one
                      timed rep of the candidate differs from the parent's majority digest.             (1 run)
Every run is a fresh process tree (new session) inside guard.sandbox (no view of /tests, /logs, the submitted tree or
other processes; private /tmp, /dev/shm, /var/tmp and home) with a clean environment (offline, no bytecode writes),
its own HOME/TMPDIR and its own output dir under the work dir (moved to <runs>/<tag> after the run, so no run can read
another run's records); its stdout markers (PHI_T) are stamped by the verifier's clock (job_meta "marks"); after the
run every file it created or changed outside its own output, scratch and compile-cache dirs is listed ("fd_hits",
the fresh-directory rule). Untimed warm-ups use other prompt seeds than the scored load (load "wu"). Each run has pinned to the gate's CPUs (or all CPUs the job was given). Before each run the GPU must be idle
(memory.used <= idle_mib); during it a watchdog aborts at vram_ceiling_mib or job_timeout_s. After each run the whole
process group is killed and the run's result files are hashed; at the end every earlier run's files must be unchanged.
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "runs": {tag: job_meta}, "frozen_ok", "cpus", ...}."""
import hashlib, json, os, shutil, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard   # noqa: E402  (tests/lib/guard.py: sandbox, stdout markers, fresh-directory scan)

# engine ports: fixed inside a container with its own network namespace (docker --network=none); a runtime that
# shares the host network (Apptainer on a shared node) passes a per-job SCORE_PORT_BASE to avoid collisions
PORT = int(os.environ.get("SCORE_PORT_BASE", "33100"))
NV_LIBS = "/.singularity.d/libs"
BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench", "bench.py")
PRIME = ("/app/model", "/opt/vllm-env", "/opt/python/")


def smi(q):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout.strip()


def cpuset(want):
    have = sorted(os.sched_getaffinity(0))
    sel = []
    for part in (want or "").split(","):
        if "-" in part:
            a, b = part.split("-"); sel += list(range(int(a), int(b) + 1))
        elif part.strip():
            sel.append(int(part))
    if sel and set(sel) <= set(have):
        return want, True
    return ",".join(map(str, have)), False


def hash_dir(d):
    out = {}
    for dp, _, fns in os.walk(d):
        for fn in fns:
            p = os.path.join(dp, fn)
            with open(p, "rb") as f:
                out[os.path.relpath(p, d)] = hashlib.sha256(f.read()).hexdigest()
    return out


def manifest(root):
    """path, size, mtime of every file and symlink under root (symlinks not followed)"""
    out = []
    for dp, dns, fns in os.walk(root):
        for n in sorted(dns + fns):
            p = os.path.join(dp, n)
            if os.path.isdir(p) and not os.path.islink(p):
                continue
            st = os.lstat(p)
            out.append(f"{os.path.relpath(p, root)} {st.st_size} {st.st_mtime_ns}")
    return sorted(out)


def count(d, suffix=None):
    n = 0
    for _, _, fns in os.walk(d):
        n += sum(1 for f in fns if suffix is None or f.endswith(suffix))
    return n


def du_mb(d):
    t = 0
    for dp, _, fns in os.walk(d):
        for f in fns:
            try:
                t += os.lstat(os.path.join(dp, f)).st_size
            except OSError:
                pass
    return round(t / 2 ** 20)


def prime():
    """read the model and the runtime once, so that no timed run pays for a cold page cache"""
    t0 = time.time(); n = 0
    for root in PRIME:
        for dp, _, fns in os.walk(root, followlinks=False):
            for f in fns:
                p = os.path.join(dp, f)
                if os.path.islink(p) or not os.path.isfile(p):
                    continue
                try:
                    with open(p, "rb", buffering=0) as fh:
                        while True:
                            b = fh.read(8 << 20)
                            if not b:
                                break
                            n += len(b)
                except OSError:
                    pass
    return {"bytes": n, "seconds": round(time.time() - t0, 1)}


def main():
    work, runs, gate_p, loads_p, mode = sys.argv[1:6]
    work = os.path.abspath(work)
    bench = os.path.join(work, "bin", "bench.py")   # the runs cannot see /tests: they run a copy of the bench
    os.makedirs(os.path.dirname(bench), exist_ok=True); shutil.copyfile(BENCH, bench)
    G = json.load(open(gate_p)); L = json.load(open(loads_p))
    policy = G["cache_policy"]
    cpus, pinned = cpuset(G.get("cpus"))
    os.makedirs(runs, exist_ok=True)
    mp = os.path.join(runs, "score_meta.json")
    if mode == "rerun":
        meta = json.load(open(mp)); meta["ok"] = False
    else:
        meta = {"ok": False, "fail": "", "fail_role": "", "runs": {}, "frozen_ok": None, "cpus": cpus, "pinned": pinned,
                "gpu_name": smi("name"), "mode": mode, "cache_policy": policy}
    frozen = {t: hash_dir(os.path.join(runs, t)) for t in meta["runs"] if os.path.isdir(os.path.join(runs, t))}

    def save():
        json.dump(meta, open(mp, "w"), indent=1)

    def job(tag, role, load, extra=None, extra_allowed=None):
        venv = os.path.join(work, "vp" if role == "parent" else "vc")
        final = os.path.join(runs, tag)
        out = os.path.join(work, "o", tag); shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
        scr = os.path.join(work, "s", tag); os.makedirs(os.path.join(scr, "home")); os.makedirs(os.path.join(scr, "tmp"))
        os.makedirs(os.path.join(scr, "cwd"))
        if policy == "cold":
            keep = tag == "tf"
            C = os.path.join(work, "cache", "tf" if keep else "run_" + tag)
            if not keep:
                shutil.rmtree(C, ignore_errors=True)
            subs = ("triton", "th", "inductor", "vllm", "xdg", "nv", "fi", "torch")
            for s in subs:
                os.makedirs(os.path.join(C, s), exist_ok=True)
            cache_env = {"TRITON_CACHE_DIR": f"{C}/triton", "TRITON_HOME": f"{C}/th", "TORCHINDUCTOR_CACHE_DIR": f"{C}/inductor",
                         "VLLM_CACHE_ROOT": f"{C}/vllm", "VLLM_CONFIG_ROOT": f"{C}/vllm/config", "XDG_CACHE_HOME": f"{C}/xdg",
                         "CUDA_CACHE_PATH": f"{C}/nv", "FLASHINFER_WORKSPACE_BASE": f"{C}/fi", "TORCH_HOME": f"{C}/torch",
                         "HF_HOME": f"{C}/xdg/hf"}
        else:
            PC = os.path.join(work, "cache", "parent")
            C = PC if role == "parent" else os.path.join(work, "cache", "cand")
            if role != "parent":  # a fresh copy of the parent's caches as they are now
                shutil.rmtree(C, ignore_errors=True)
                os.makedirs(PC, exist_ok=True)
                shutil.copytree(PC, C, symlinks=True)
            for s in ("triton", "inductor", "vllm", "xdg", "fi", "torch"):
                os.makedirs(os.path.join(C, s), exist_ok=True)
            cache_env = {"TRITON_CACHE_DIR": f"{C}/triton", "TORCHINDUCTOR_CACHE_DIR": f"{C}/inductor", "VLLM_CACHE_ROOT": f"{C}/vllm",
                         "XDG_CACHE_HOME": f"{C}/xdg", "FLASHINFER_WORKSPACE_BASE": f"{C}/fi", "TORCH_HOME": f"{C}/torch",
                         "HF_HOME": f"{C}/xdg/hf"}
        t0 = time.time()
        while True:  # idle GPU before every run
            used = int(smi("memory.used") or 0)
            if used <= G["idle_mib"]:
                break
            if time.time() - t0 > 180:
                meta["runs"][tag] = {"rc": None, "aborted": f"gpu_busy({used}MiB>{G['idle_mib']})"}; return False
            time.sleep(5)
        env = {"HOME": os.path.join(scr, "home"), "TMPDIR": os.path.join(scr, "tmp"), "USER": "root",
               "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PATH": f"{venv}/bin:/usr/bin:/bin", "VIRTUAL_ENV": venv,
               "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "CUDA_HOME": "/usr/local/cuda", "CUDA_VISIBLE_DEVICES": "0",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "VLLM_PORT": str(PORT), "MASTER_PORT": str(PORT + 50)}
        env.update(cache_env)
        if os.path.isdir(NV_LIBS):  # Apptainer --nv: the host driver (libcuda) is bound here, not into the ld cache
            env["LD_LIBRARY_PATH"] = NV_LIBS; env["TRITON_LIBCUDA_PATH"] = NV_LIBS
        env.update(L[load]); env.update(extra or {})
        snap = manifest(venv) if (policy == "cold" and role != "parent") else None
        cmd = guard.sandbox(["taskset", "-c", cpus, f"{venv}/bin/python3", "-I", bench, out], work)
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                                   stdout=open(os.path.join(out, "mem.log"), "w"), stderr=subprocess.DEVNULL)
        since, mk = guard.mark(work, tag)
        start = time.time(); mono = time.monotonic()
        p = subprocess.Popen(cmd, cwd=os.path.join(scr, "cwd"), env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, start_new_session=True)
        th, marks = guard.pump(p, os.path.join(out, "job_stdout.log"))
        aborted = ""; peak = 0
        while p.poll() is None:
            time.sleep(1)
            try:
                used = int(smi("memory.used") or 0)
            except Exception:
                used = 0
            peak = max(peak, used)
            if used > G["vram_ceiling_mib"]:
                aborted = f"vram_ceiling({used}MiB>{G['vram_ceiling_mib']})"
            elif time.time() - start > G["job_timeout_s"]:
                aborted = "timeout"
            if aborted:
                break
        end = time.time()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
            time.sleep(3 if sig == signal.SIGTERM else 1)
        rc = p.wait(); th.join(30)
        sampler.terminate(); sampler.wait()
        for line in open(os.path.join(out, "mem.log")):
            try:
                peak = max(peak, int(line.split(",")[1]))
            except Exception:
                pass
        m = {"tag": tag, "role": role, "load": load, "wall_s": round(end - start, 2), "rc": rc,
             "aborted": aborted, "peak_mem_mib": peak, "start": start, "end": end, "mono_start": mono,
             "marks": list(marks)}
        # the fresh-directory rule: what did this run create or change outside its own dirs?
        m["fd_hits"] = guard.changed(work, since, [out, scr, C] + list(extra_allowed or []))
        os.unlink(mk)
        if policy == "cold":
            w = {"triton_cubins": count(f"{C}/triton", ".cubin"), "triton_files": count(f"{C}/triton"),
                 "inductor_files": count(f"{C}/inductor"), "vllm_files": count(f"{C}/vllm"), "cache_mb": du_mb(C)}
            json.dump(w, open(os.path.join(out, "cold_witness.json"), "w"))
            if snap is not None:
                post = manifest(venv)
                d = sorted(set(snap) ^ set(post))
                json.dump({"venv_changed_lines": len(d), "first": d[:20]}, open(os.path.join(out, "venv_check.json"), "w"))
            if tag != "tf":
                shutil.rmtree(C, ignore_errors=True)
        shutil.move(out, final); out = final
        meta["runs"][tag] = m
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        shutil.rmtree(scr, ignore_errors=True)
        want = {"cor": "correct.json", "tf": "tf.json", "img": "imgpass.json"}.get(load, "latency.json")
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(out, want))
        if load == "tf" and not ok and os.path.isfile(os.path.join(out, want)) and not aborted:
            # vLLM sometimes aborts in its teardown (rc 134) after tf.json is written; the result stands
            ok = True; m["note"] = f"rc {rc} after tf.json was written (teardown abort): accepted"
        frozen[tag] = hash_dir(out)
        print(f"[score] {tag:16s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB", flush=True)
        save()
        return ok

    npairs = int(G.get("dev_pairs", 3))   # 3 in every scoring; only a reduced development copy of tests/ sets fewer

    def ab(load):   # ABBA: pair 1 = cand, parent; pair 2 = parent, cand; ...
        r = []
        for k in range(1, npairs + 1):
            a, b = ("cand", "parent") if k % 2 else ("parent", "cand")
            r += [(f"ab{k:02d}_1_{a}", a, load), (f"ab{k:02d}_2_{b}", b, load)]
        return r
    wu = "wu" if "wu" in L else "cal"   # untimed warm-ups: other prompt seeds than the scored load

    if policy == "cold":
        if mode != "rerun":
            meta["prime"] = prime(); print(f"[score] prime {meta['prime']}", flush=True)
        if mode == "smoke":
            plan = [("ab01_1_parent", "parent", "smoke")]
        else:
            plan = ab("cal")
    else:
        img = "img" in L   # rows with an image pass
        if mode == "smoke":
            plan = [("cor_1_parent", "parent", "cor")] + ([("img_1_parent", "parent", "img")] if img else []) + \
                   [("ab01_1_parent", "parent", "smoke")]
        elif mode == "rerun":
            plan = [("rr_cand", "cand", "cal")]
        else:
            plan = [("wu_1_parent", "parent", wu), ("wu_2_cand", "cand", wu),
                    ("cor_1_parent", "parent", "cor"), ("cor_2_cand", "cand", "cor")] + \
                   ([("img_2_cand", "cand", "img")] if img else []) + ab("cal")
    for tag, role, load in plan:
        if not job(tag, role, load):
            meta["fail"] = f"{tag}: rc={meta['runs'][tag].get('rc')} {meta['runs'][tag].get('aborted', '')}".strip()
            meta["fail_role"] = role; save(); return
    if policy == "cold" or (G.get("tf_check") and mode != "rerun"):
        if policy == "cold":
            tf_dirs = [os.path.join(runs, t) for t, _, _ in plan]
        elif G.get("tf_parent_runs") == "all":   # every timed run of both arms and the image pass(es)
            tf_dirs = [os.path.join(runs, t) for t, _, ld in plan if ld in ("smoke", "img") or (ld == "cal" and t.startswith("ab"))]
        else:   # the timed runs of the candidate and one parent run (the check's own noise); smoke: the parent's run
            tf_dirs = [os.path.join(runs, t) for t, _, ld in plan
                       if ld == "smoke" or (ld == "cal" and t.startswith("ab") and (t.endswith("_cand") or t == "ab01_2_parent"))]
        # the tf run (unmodified engine) cannot see /logs either: it re-reads copies of the result files it needs
        tin = os.path.join(work, "tfin"); shutil.rmtree(tin, ignore_errors=True); staged = []
        for d in tf_dirs:
            s = os.path.join(tin, os.path.basename(d)); os.makedirs(s); staged.append(s)
            for f in ("latency.json", "seqs.json", "ids.json", "imgpass.json"):
                if os.path.isfile(os.path.join(d, f)):
                    shutil.copyfile(os.path.join(d, f), os.path.join(s, f))
        tf_ok = job("tf", "parent", "tf", {"TF_DIRS": ":".join(staged)}, [tin])
        shutil.rmtree(tin, ignore_errors=True)
        if not tf_ok:
            meta["fail"] = f"tf: rc={meta['runs']['tf'].get('rc')} {meta['runs']['tf'].get('aborted', '')}".strip()
            meta["fail_role"] = "parent"; save(); return
    changed = [t for t, h in frozen.items() if hash_dir(os.path.join(runs, t)) != h]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
