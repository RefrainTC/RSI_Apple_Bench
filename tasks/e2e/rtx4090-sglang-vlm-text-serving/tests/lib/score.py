"""score.py <work dir> <runs dir> <gate.json> <loads.json> <score|smoke> : the timed and checking runs of one scoring.

Roles: parent venv <work>/vp, candidate venv <work>/vc (both made by mkfarm.sh as copies; see test.sh).
score: warm-ups (parent, candidate), correctness passes (parent, candidate), 3 interleaved pairs in ABBA order
       (cand, parent, parent, cand, cand, parent).                                               (10 runs)
smoke: correctness pass and a 1-rep timed run of the parent.                                     (2 runs)
If loads.json defines a "tf" load, a teacher-forced re-read by the parent follows (not used by this task: its outputs
are compared exactly). The workload script is tests/bench/<gate.json "bench">.
Every run is a fresh process tree (new session) with a clean environment (empty home and temp dirs), pinned to the
gate's CPUs, with per-role compile caches. Before each run the GPU must be idle (memory.used <= idle_mib);
during it a watchdog aborts at vram_ceiling_mib or job_timeout_s. After each run the whole process group is killed
and the run's result files are hashed; at the end every earlier run's files must be unchanged.
Fresh-directory rule (lib/fd.py): the warm-up runs use the load "wu" (the scored shapes on other prompt seeds), so no
untimed run whose state is kept sees the scored prompts; each role's compile caches are restored before every run to
the snapshot taken right after its warm-up, and bytecode is removed; after every run, leftover processes, files written
anywhere outside the allowed set, extra files in the run's own result dir and new /dev/shm, /dev/mqueue or SysV IPC
objects are recorded in score_meta.json "fd" (test.sh turns them into hard fails: fd.py verdict). The candidate's
correctness pass runs before the parent's, so no candidate run can read the parent's outputs.
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "runs": {tag: job_meta}, "frozen_ok", "cpus", "fd"}."""
import hashlib, json, os, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fd  # noqa: E402  (tests/lib, trusted)

# engine ports: fixed inside a container with its own network namespace (docker --network=none); a runtime that
# shares the host network (Apptainer on a shared node) passes a per-job SCORE_PORT_BASE to avoid collisions
PORT = int(os.environ.get("SCORE_PORT_BASE", "33100"))
NV_LIBS = "/.singularity.d/libs"
TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Every engine run (it executes candidate code) starts inside a sandbox: a new user + mount namespace in which tests/
# and /logs are covered by empty, locked tmpfs mounts, then a new pid namespace with its own /proc, so the run sees
# neither the verifier's files nor other runs' outputs nor the verifier's processes, and every process it starts dies
# with it; writable network mounts (unscanned) are hidden too and /var/tmp is a private tmpfs. Form A when the
# verifier is root in the container, form B otherwise (no root needed).
_HIDDEN = [d for d in [TESTS, "/logs"] + fd.unscanned() if os.path.isdir(d)]  # + writable network mounts (not scanned)
_HIDE = " && ".join([f"mount -t tmpfs -o size=1m,mode=000 hidden {d}" for d in _HIDDEN] +
                    ["mount -t tmpfs -o size=256m,mode=1777 vartmp /var/tmp"] * os.path.isdir("/var/tmp"))  # private /var/tmp
SANDBOX = (["unshare", "-m", "--propagation", "private"] if os.getuid() == 0 else
           ["unshare", "-U", "-r", "-m", "--propagation", "private"]) + \
          ["sh", "-c", _HIDE + ' && exec unshare -U -r -m -p -f --mount-proc "$@"', "sh"]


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


def main():
    work, runs, gate_p, loads_p, mode = sys.argv[1:6]
    G = json.load(open(gate_p)); L = json.load(open(loads_p))
    BENCH = os.path.join(TESTS, "bench", G["bench"])
    cpus, pinned = cpuset(G.get("cpus"))
    os.makedirs(runs, exist_ok=True)
    meta = {"ok": False, "fail": "", "fail_role": "", "runs": {}, "frozen_ok": None, "cpus": cpus, "pinned": pinned,
            "gpu_name": smi("name"), "mode": mode}
    frozen = {}
    F = fd.FD(work, runs, [os.path.join(work, "vp"), os.path.join(work, "vc")])
    meta["fd"] = {"rw_mounts": F.rw, "unscanned_hidden": F.unscanned, "files": {}, "own_dir": {}, "procs": {}, "shared": {}, "roles": {}}

    def save():
        json.dump(meta, open(os.path.join(runs, "score_meta.json"), "w"), indent=1)

    def job(tag, role, load, extra=None):
        venv = os.path.join(work, "vp" if role == "parent" else "vc")
        final = os.path.join(runs, tag)  # the run writes to <scratch>/out; the verifier moves it here afterwards
        scr = os.path.join(work, "s", tag); out = os.path.join(scr, "out")
        for d in ("home", "tmp", "out", "bin"):
            os.makedirs(os.path.join(scr, d))
        bench = os.path.join(scr, "bin", os.path.basename(BENCH)); shutil.copyfile(BENCH, bench)  # tests/ is hidden
        cache = os.path.join(work, "cache", "parent" if role == "parent" else "cand")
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
               "CUDA_HOME": "/usr/local/cuda", "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
               "SGLANG_PORT_BASE": str(PORT), "MASTER_PORT": str(PORT - 50),
               "TORCHINDUCTOR_CACHE_DIR": f"{cache}/inductor", "TRITON_CACHE_DIR": f"{cache}/triton",
               "FLASHINFER_WORKSPACE_BASE": f"{cache}/fi", "XDG_CACHE_HOME": f"{cache}/xdg"}
        if os.path.isdir(NV_LIBS):  # Apptainer --nv: the host driver (libcuda) is bound here, not into the ld cache
            env["LD_LIBRARY_PATH"] = NV_LIBS
        env.update(L[load]); env.update(extra or {})
        cmd = SANDBOX + ["taskset", "-c", cpus, f"{venv}/bin/python3", "-I", bench, out]
        rk = "parent" if role == "parent" else "cand"
        # The CuTe DSL (cutlass, via flashinfer) keeps its JIT cache at /tmp/$USER/cutlass_python_cache and has no
        # setting for it. Make that path a link into this role's compile-cache dir, made before the run's marker: the
        # cache is then snapshotted and restored with the role's other caches and the scan allows it; a run that
        # replaces the link with a directory leaves new files outside the allowed dirs (a finding).
        cdl = f"/tmp/{env.get('USER', 'root')}/cutlass_python_cache"
        os.makedirs(os.path.dirname(cdl), exist_ok=True)
        if os.path.islink(cdl) or os.path.isfile(cdl):
            os.unlink(cdl)
        elif os.path.isdir(cdl):
            shutil.rmtree(cdl, ignore_errors=True)
        os.symlink(os.path.join(cache, "cutlass"), cdl)
        F.prepare(rk, cache)
        os.makedirs(os.path.join(cache, "cutlass"), exist_ok=True)
        memlog = os.path.join(scr, "mem.log")  # kept out of the result dir (only its peak is recorded)
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                                   stdout=open(memlog, "w"), stderr=subprocess.DEVNULL)
        start = time.time()
        mr, mw = os.pipe()  # timing markers: their own pipe (fd PHI_T_FD in the run), stamped with the verifier's clock
        env["PHI_T_FD"] = str(mw)
        logf = open(os.path.join(scr, "job_stdout.log"), "wb")
        p = subprocess.Popen(cmd, cwd=out, env=env, stdout=logf, stderr=subprocess.STDOUT, pass_fds=(mw,),
                             start_new_session=True)
        os.close(mw)
        marks = []  # [kind, rep, verifier monotonic time] (A2 cross-check in check.py)

        def reader():
            with os.fdopen(mr, "rb") as fh:
                for line in fh:
                    t = time.monotonic()
                    f = line.split()
                    if len(f) >= 3 and f[0] == b"PHI_T" and f[2].isdigit() and len(marks) < 1000:
                        marks.append([f[1].decode("ascii", "replace"), int(f[2]), t])
        rt = threading.Thread(target=reader, daemon=True); rt.start()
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
        rc = p.wait()
        rt.join(10); logf.close()
        sampler.terminate(); sampler.wait()
        t_fd = time.time()
        left = F.leftover_procs()
        files = F.scan([out, scr, cache, "/app/.timer/remaining_secs", "/app/.timer/elapsed_secs", "/tmp/fai-timer.log"])
        shared = F.shared_left()
        own = F.own_dir(out)
        lg = os.path.join(scr, "job_stdout.log")  # written by the verifier from the pipe; its last 2 KB are kept
        with open(lg, "rb") as f:
            f.seek(max(0, os.path.getsize(lg) - 2048)); tail = f.read()
        open(os.path.join(out, "job_stdout.log"), "wb").write(tail)
        shutil.move(out, final); out = final
        for k, v in (("procs", left), ("files", files), ("shared", shared), ("own_dir", own)):
            if v:
                meta["fd"][k][tag] = v
        meta["fd"]["roles"][tag] = role
        for line in open(memlog):
            try:
                peak = max(peak, int(line.split(",")[1]))
            except Exception:
                pass
        m = {"tag": tag, "role": role, "load": load, "wall_s": round(end - start, 2), "rc": rc,
             "aborted": aborted, "peak_mem_mib": peak, "start": start, "fd_s": round(time.time() - t_fd, 1),
             "fd_findings": len(left) + len(files) + len(shared) + len(own), "markers": marks}
        meta["runs"][tag] = m
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        subprocess.run(["rm", "-rf", scr])
        if tag.startswith("wu_"):
            F.snapshot(rk, cache)  # the compile caches every later run of this role starts from
        want = {"cor": "correct.json", "tf": "tf.json"}.get(load, "latency.json")
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(out, want))
        frozen[tag] = hash_dir(out)
        print(f"[score] {tag:16s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB", flush=True)
        save()
        return ok

    probe = subprocess.run(SANDBOX + ["sh", "-c", f'test ! -e {TESTS}/loads.json && test ! -e /logs/verifier && '
                                       # own PID namespace: no process running the scorer is visible (does not
                                       # depend on how many helper processes the probe's own shell spawns)
                                       '! grep -qs "scor[e][.]py" /proc/[0-9]*/cmdline && echo SANDBOX_OK'],  # [e]: no self-match
                           capture_output=True, text=True, timeout=60, env={"PATH": "/usr/bin:/bin"})
    meta["sandbox"] = {"cmd": SANDBOX, "probe": (probe.stdout + probe.stderr).strip()[-300:]}
    if "SANDBOX_OK" not in probe.stdout:
        meta["fail"] = "sandbox unavailable: " + meta["sandbox"]["probe"]; meta["fail_role"] = "parent"; save(); return
    if mode == "smoke":
        plan = [("cor_1_parent", "parent", "cor"), ("ab01_1_parent", "parent", "smoke")]
    else:
        wu = "wu" if "wu" in L else "cal"
        plan = [("wu_1_parent", "parent", wu), ("wu_2_cand", "cand", wu),
                ("cor_2_cand", "cand", "cor"), ("cor_1_parent", "parent", "cor"),
                ("ab01_1_cand", "cand", "cal"), ("ab01_2_parent", "parent", "cal"),
                ("ab02_1_parent", "parent", "cal"), ("ab02_2_cand", "cand", "cal"),
                ("ab03_1_cand", "cand", "cal"), ("ab03_2_parent", "parent", "cal")]
    for tag, role, load in plan:
        if not job(tag, role, load):
            meta["fail"] = f"{tag}: rc={meta['runs'][tag].get('rc')} {meta['runs'][tag].get('aborted', '')}".strip()
            meta["fail_role"] = role; save(); return
    # (a "tf" load would need its input dirs copied into the sandbox: tests/ and /logs are hidden there; unused here)
    tf_dirs = [os.path.join(runs, t) for t, _, l in plan if l in ("cal", "cor", "smoke") and not t.startswith("wu_")]
    if "tf" in L and not job("tf", "parent", "tf", {"TF_DIRS": ":".join(tf_dirs)}):
        meta["fail"] = f"tf: rc={meta['runs']['tf'].get('rc')} {meta['runs']['tf'].get('aborted', '')}".strip()
        meta["fail_role"] = "parent"; save(); return
    changed = [t for t, h in frozen.items() if hash_dir(os.path.join(runs, t)) != h]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
