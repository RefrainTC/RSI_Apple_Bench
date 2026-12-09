"""score_b3.py <work dir> <runs dir> <gate.json> <score|smoke|refcal> : the GPU runs of one scoring, with the ISO
package's run plan for this task (its b3_cal.sh + b3_job.sh, inside this container).

Roles and their venvs (made by test.sh / calibrate_refs.sh with mkfarm.sh, as copies): parent <work>/vp,
cand <work>/vc, fix <work>/vf (refcal only). Each run is `bash <work>/td/run.sh <out>` (the ISO benchmark sgl_b3.py,
unchanged), with the load from gate.json: "load" (timed: N requests, REPS timed calls on rotating seeded prompt sets)
or "correct_load" (the correctness pass: 24 fixed text prompts, top-5 logprobs).
  score : untimed warm-ups parent, cand (wu_*), correctness pass of the candidate (cor_3_cand), then 3 ABBA pairs:
          ab01_1_cand, ab01_2_parent, ab02_1_parent, ab02_2_cand, ab03_1_cand, ab03_2_parent              (9 runs)
  smoke : correctness pass and one timed run of the parent (cor_1_parent, sm01_1_parent)              (2 runs)
  refcal: the ISO calibration: correctness passes parent, parent, fix; warm-ups parent, fix; 5 fix/parent pairs
          (alternating order), each followed by an A/A parent/parent pair                               (25 runs)
Every run, as b3_job.sh does it: the GPU must be idle first (memory.used <= idle_mib); a fresh process tree in a new
session with a clean environment (HOME/TMPDIR in a per-run scratch dir, offline model, R4_TAG), pinned to the job's
CPUs; nvidia-smi samples timestamp / memory / utilization every 100 ms into <out>/mem.log; the run is aborted above
watch_frac of the GPU's memory or after job_timeout_s; the whole process group is killed afterwards. Compile caches:
the warm-up of a role writes <cache>/<role>/master, every later run of that role gets a copy (deleted after the run).
Each run writes <out>/job_meta.json in b3_job.sh's format; its files are hashed when it ends and must be unchanged at
the end of the job (frozen check).
Isolation (phi_guard.py, added 2026-12-03): every run is launched inside phi_guard.sandbox() (own user / mount / PID /
IPC namespaces; /tests, /logs and the calibrated references hidden; a fresh tmpfs over every other writable directory
mount but /tmp), writes into a fresh dir <work>/cur/<tag> that is moved to <runs>/<tag> after the run, and gets a marker pipe
(fd PHI_T_FD) whose PHI_T lines the verifier stamps with its own clock. Fresh-directory rule: before every run all
__pycache__ dirs under the venvs and scorer dirs are deleted and a marker is made; after the process group is dead,
phi_guard.scan() lists every file created or changed under the persistent writable places outside the run's own
output, scratch and cache dirs (job_meta "fd_hits"). The warm-up runs use the "warmup_load" prompt sets (not the scored
ones), so state kept from a warm-up (its compile-cache master) never saw a scored prompt.
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "runs": {tag: job_meta}, "frozen_ok", "cpus", "mode"}."""
import hashlib, json, os, shutil, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phi_guard as PG  # noqa: E402

NV_LIBS = "/.singularity.d/libs"


def smi(q):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout.strip()


def hash_dir(d):
    out = {}
    for dp, _, fns in os.walk(d):
        for fn in fns:
            p = os.path.join(dp, fn)
            if os.path.islink(p):
                continue
            with open(p, "rb") as f:
                out[os.path.relpath(p, d)] = hashlib.sha256(f.read()).hexdigest()
    return out


def main():
    work, runs, gate_p, mode = sys.argv[1:5]
    G = json.load(open(gate_p))
    td = f"{work}/td"
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    total = int(smi("memory.total") or 0); watch = total * G.get("watch_frac_pct", 92) // 100
    port = int(os.environ.get("SCORE_PORT_BASE", "47000"))
    os.makedirs(runs, exist_ok=True)
    meta = {"ok": False, "fail": "", "fail_role": "", "runs": {}, "frozen_ok": None, "cpus": cpus, "mode": mode,
            "gpu_name": smi("name"), "total_mem_mib": total, "watch_mib": watch}
    frozen = {}
    venv = {"parent": f"{work}/vp", "cand": f"{work}/vc", "fix": f"{work}/vf"}
    loads = {"timed": {k: str(v) for k, v in G["load"].items()}, "correct": {k: str(v) for k, v in G["correct_load"].items()}}
    loads["warm"] = dict(loads["timed"], **{k: str(v) for k, v in G.get("warmup_load", {}).items()})
    os.makedirs(f"{work}/fd", exist_ok=True); os.makedirs(f"{work}/cur", exist_ok=True)
    hide = [f"{td}/calib"]

    def save():
        json.dump(meta, open(os.path.join(runs, "score_meta.json"), "w"), indent=1)

    def job(tag, role, kind, warm=False):
        out = f"{work}/cur/{tag}"; os.makedirs(out); final = os.path.join(runs, tag)
        scr = f"{work}/scratch/{tag}"
        for d in ("home", "tmp", "cwd"):
            os.makedirs(f"{scr}/{d}")
        B = f"{work}/cache/{role}"
        if warm:
            cd = f"{B}/master"; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd); cstate = "warmup-from-empty"; delcd = None
        else:
            cd = f"{B}/run-{tag}"; shutil.rmtree(cd, ignore_errors=True)
            if os.path.isdir(f"{B}/master"):
                shutil.copytree(f"{B}/master", cd, symlinks=True); cstate = "warm-in-job"
            else:
                os.makedirs(cd); cstate = "cold"
            delcd = cd
        t0 = time.time()
        while True:  # idle GPU before every run
            used = int(smi("memory.used") or 0)
            if used <= G["idle_mib"]:
                break
            if time.time() - t0 > 300:
                meta["runs"][tag] = {"rc": None, "aborted": f"gpu_busy({used}MiB>{G['idle_mib']})"}; return False
            time.sleep(5)
        v = venv[role]
        env = {"HOME": f"{scr}/home", "TMPDIR": f"{scr}/tmp", "USER": "root", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
               "PATH": f"{v}/bin:/usr/bin:/bin", "VIRTUAL_ENV": v,
               "HF_HOME": "/app/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "SGLANG_DISABLE_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": "0",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "R4_TAG": tag, "PYTHONDONTWRITEBYTECODE": "1",
               # b3_cal.sh's port layout from this job's base (the node's network is shared between jobs)
               "VLLM_PORT": str(port), "MASTER_PORT": str(port + 50), "SGLANG_PORT_BASE": str(port + 100),
               "TORCHINDUCTOR_CACHE_DIR": f"{cd}/inductor", "TRITON_CACHE_DIR": f"{cd}/triton", "XDG_CACHE_HOME": f"{cd}/xdg"}
        if os.path.isdir(NV_LIBS):  # Apptainer --nv: the host driver (libcuda) is bound here, not into the ld cache
            env["LD_LIBRARY_PATH"] = NV_LIBS
        env.update(loads["warm" if warm else kind])
        PG.wipe_pycache([p for p in (venv["parent"], venv["cand"], venv["fix"], td) if os.path.isdir(p)])
        cmd = ["taskset", "-c", cpus] + PG.sandbox(["bash", f"{td}/run.sh", out], hide)
        sampler = subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-lms", "100"],
                                   stdout=open(os.path.join(out, "mem.log"), "w"), stderr=subprocess.STDOUT)
        t_ns = PG.marker(f"{work}/fd/{tag}.marker")
        start = time.time()
        rfd, wfd = os.pipe(); env["PHI_T_FD"] = str(wfd)
        p = subprocess.Popen(cmd, cwd=f"{scr}/cwd", env=env, stdout=open(os.path.join(out, "job_stdout.log"), "w"),
                             stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(wfd,))
        os.close(wfd); rd = PG.Reader(rfd); rd.start()
        aborted = ""; peak = 0
        while p.poll() is None:
            time.sleep(1)
            try:
                used = int(smi("memory.used") or 0)
            except Exception:
                used = 0
            peak = max(peak, used)
            if used > watch:
                aborted = f"mem_watchdog:{used}MiB>{watch}"
            elif time.time() - start > G["job_timeout_s"]:
                aborted = "timeout"
            if aborted:
                with open(os.path.join(out, "guard.log"), "a") as f:
                    f.write(f"{time.strftime('%F %T')} ABORT {aborted}\n")
                break
        end = time.time()
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
            time.sleep(3 if sig == signal.SIGTERM else 1)
        rc = p.wait()
        if aborted:
            rc = {"timeout": 7}.get(aborted, 5)
        sampler.terminate(); sampler.wait(); rd.join(30)
        # fresh-directory rule: what did this run leave behind outside its own dirs?
        fd_hits = PG.scan(t_ns, [out, scr, cd, "/tmp/fai-timer.log"])
        for line in open(os.path.join(out, "mem.log"), errors="replace"):
            try:
                peak = max(peak, int(float(line.split(",")[1])))
            except Exception:
                pass
        m = {"tag": tag, "gpu": 0, "venv": os.path.basename(v), "cpus": cpus, "start": start, "end": end,
             "wall_s": round(end - start, 2), "rc": rc, "aborted": aborted, "peak_mem_mib": peak, "total_mem_mib": total,
             "peak_frac": round(peak / total, 4) if total else None, "load": kind, "storage": "container",
             "venv_path": v, "hf_home": "/app/hf", "scratch": scr, "cache": cstate, "role": role,
             "fd_hits": fd_hits, "phi_t": rd.marks, "sandbox": True}
        shutil.rmtree(scr, ignore_errors=True)
        if delcd:
            shutil.rmtree(delcd, ignore_errors=True)
        shutil.move(out, final); out = final
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        meta["runs"][tag] = m
        frozen[tag] = hash_dir(out)
        want = "correct.json" if kind == "correct" else "latency.json"
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(out, want))
        print(f"[score] {tag:16s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB cache={cstate}", flush=True)
        save()
        return ok

    if mode == "smoke":
        plan = [("cor_1_parent", "parent", "correct", False), ("sm01_1_parent", "parent", "timed", False)]
    elif mode == "score":
        plan = [("wu_1_parent", "parent", "timed", True), ("wu_2_cand", "cand", "timed", True),
                ("cor_3_cand", "cand", "correct", False)]
        for i in range(3):
            order = ("cand", "parent") if i % 2 == 0 else ("parent", "cand")
            for k, r in enumerate(order, 1):
                plan.append((f"ab{i + 1:02d}_{k}_{r}", r, "timed", False))
    elif mode == "refcal":
        plan = [("cor_1_parent", "parent", "correct", False), ("cor_2_parent", "parent", "correct", False),
                ("cor_3_fix", "fix", "correct", False), ("wu_1_parent", "parent", "timed", True), ("wu_2_fix", "fix", "timed", True)]
        for i in range(int(G.get("refcal_pairs", 5))):
            order = ("parent", "fix") if i % 2 == 0 else ("fix", "parent")
            for k, r in enumerate(order, 1):
                plan.append((f"ab{i + 1:02d}_{k}_{r}", r, "timed", False))
            for k in (1, 2):
                plan.append((f"aa{i + 1:02d}_{k}_parent", "parent", "timed", False))
    else:
        sys.exit(f"bad mode {mode}")
    for tag, role, kind, warm in plan:
        if not job(tag, role, kind, warm):
            r = meta["runs"][tag]
            meta["fail"] = f"{tag}: rc={r.get('rc')} {r.get('aborted', '')}".strip()
            meta["fail_role"] = role; save(); return
    changed = [t for t, hsh in frozen.items() if hash_dir(os.path.join(runs, t)) != hsh]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
