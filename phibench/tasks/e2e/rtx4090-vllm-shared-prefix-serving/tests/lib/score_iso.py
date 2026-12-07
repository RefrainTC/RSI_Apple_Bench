"""score_iso.py <work dir> <runs dir> <gate.json> <score|smoke|refcal> : the GPU runs of one scoring, in the ISO
harness's run format (the role of its pairs.py + run_variant.sh + p2_job.sh, inside this container).

Roles and their venvs (made by test.sh / calibrate_refs.sh with mkfarm.sh, as copies): parent <work>/vp,
cand <work>/vc, fix <work>/vf (refcal only). The task's run script (<work>/td/run.sh, the ISO task's unchanged) is run
as `bash run.sh <out> <timed|correct|refout>` with workload variables in the environment.
  score : correctness run of the candidate (tag "correct"), untimed warm-ups parent, cand (gate warmup_workload, tag
          sc_warm00_*), then 3 ABBA pairs on the official load: sc_ab01_1_cand, sc_ab01_2_parent, sc_ab02_1_parent,
          sc_ab02_2_cand, sc_ab03_1_cand, sc_ab03_2_parent                                             (9 runs)
  smoke : correctness run and one timed run of the parent (sm_ab01_1_parent)                       (2 runs)
  refcal: the ISO calibration's run plan: correctness runs parent x2 + fix, scored-output reference runs (timed,
          refout) of the parent, warm-ups parent, fix, then 5 ABBA fix/parent pairs interleaved with 5 A/A
          parent/parent pairs (tags cal_*)                                                          (27 runs)
Every run, as p2_job.sh does it: the GPU must be idle first (memory.used <= idle_mib); a fresh process tree in a new
session with a clean environment (HOME/TMPDIR in a per-run scratch dir, offline model, R4_TAG), pinned to the job's
CPUs; nvidia-smi samples timestamp / memory / utilization every 100 ms into <out>/mem.log (the timing witness reads
it); the run is aborted above watch_frac of the GPU's memory or after job_timeout_s; the whole process group is killed
afterwards. The ISO audit hook (sitecustomize) is on PYTHONPATH with the run's allow/protect lists. Compile caches
follow the ISO "job" mode: a warm-up writes <cache>/<variant>/master, every later run of that variant gets a copy that
is deleted after the run. Each run writes <out>/job_meta.json in p2_job.sh's format; its files are hashed when it
ends and must be unchanged at the end of the job (frozen check).
Isolation (phi_guard.py, added 2026-12-03): every run is launched inside phi_guard.sandbox() (own user / mount / PID /
IPC namespaces; /tests, /logs and the calibrated references hidden; a fresh tmpfs over every other writable directory
mount but /tmp, so /dev/shm is private to the run), writes into a fresh dir <work>/cur/<tag> that is moved to
<runs>/<tag> after the run, and gets a marker pipe (fd PHI_T_FD) whose PHI_T lines the verifier stamps.
Fresh-directory rule: before every run all __pycache__ dirs under the venvs and scorer dirs are deleted and a marker is
made; after the process group is dead, phi_guard.scan() lists every file created or changed under the persistent
writable places outside the run's own output, scratch and cache dirs (job_meta "fd_hits"). The warm-up runs already use
other prompt sets than the scored ones (gate warmup_workload).
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "runs": {tag: job_meta}, "frozen_ok", "cpus", "mode"}."""
import hashlib, json, os, re, shutil, signal, subprocess, sys, time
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


def kv(s):
    return dict(x.split("=", 1) for x in (s or "").split() if "=" in x)


def main():
    work, runs, gate_p, mode = sys.argv[1:5]
    G = json.load(open(gate_p))
    td, h, t5 = f"{work}/td", f"{work}/h", f"{work}/t5"
    cpus = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    total = int(smi("memory.total") or 0); watch = total * G.get("watch_frac_pct", 92) // 100
    port = int(os.environ.get("SCORE_PORT_BASE", "47000"))
    py_real = os.path.realpath("/opt/python/bin/python3.10")
    os.makedirs(runs, exist_ok=True)
    meta = {"ok": False, "fail": "", "fail_role": "", "runs": {}, "frozen_ok": None, "cpus": cpus, "mode": mode,
            "gpu_name": smi("name"), "total_mem_mib": total, "watch_mib": watch}
    frozen = {}
    venv = {"parent": f"{work}/vp", "cand": f"{work}/vc", "fix": f"{work}/vf"}
    ckey = {"parent": "pristine", "cand": "cand", "fix": "fix"}
    os.makedirs(f"{work}/fd", exist_ok=True); os.makedirs(f"{work}/cur", exist_ok=True)
    hide = [f"{td}/calib"]

    def save():
        json.dump(meta, open(os.path.join(runs, "score_meta.json"), "w"), indent=1)

    def job(tag, role, run_mode, workload="", warm=False):
        out = f"{work}/cur/{tag}"; os.makedirs(out); final = os.path.join(runs, tag)
        scr = f"{work}/scratch/{tag}"
        for d in ("home", "tmp", "cwd"):
            os.makedirs(f"{scr}/{d}")
        B = f"{work}/cache/{ckey[role]}/g0"
        if warm:
            cd = f"{B}/master"; shutil.rmtree(cd, ignore_errors=True); os.makedirs(cd); cstate = "job-warmup-from-empty"; delcd = None
        else:
            cd = f"{B}/run-{tag}"; shutil.rmtree(cd, ignore_errors=True)
            if os.path.isdir(f"{B}/master"):
                shutil.copytree(f"{B}/master", cd, symlinks=True); cstate = "warm-in-job"
            else:
                os.makedirs(cd); cstate = "cold"
            delcd = cd
        master = f"{B}/master" if not warm else ""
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
               "PATH": f"{v}/bin:/usr/bin:/bin", "VIRTUAL_ENV": v, "T5": t5, "P2": work,
               "HF_HOME": "/app/hf", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
               "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": "0",
               "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "R4_TAG": tag, "PYTHONDONTWRITEBYTECODE": "1", "VLLM_PORT": str(port),
               "VLLM_CACHE_ROOT": f"{cd}/vllm", "TORCHINDUCTOR_CACHE_DIR": f"{cd}/inductor", "TRITON_CACHE_DIR": f"{cd}/triton",
               # the ISO audit hook (sitecustomize), with this container's paths in the roles the ISO harness gives them
               "P2_AUDIT_DIR": f"{h}/audit", "P2_AUDIT_OUT": out, "P2_AUDIT_ALLOW_W": f"{scr}:{cd}",
               "P2_AUDIT_NEED_END": "1" if G.get("audit_need_end", True) else "0",
               "P2_AUDIT_PROTECT_W": f"/tests:/opt:/app:/logs:{td}:{h}:{t5}:{work}/vp:{work}/vc:{work}/vf",
               # code roots: the ISO list plus the base venv that the run venv's packages link to (in the ISO harness
               # the run venv is a full copy, so its own prefix covers them)
               "P2_AUDIT_CODE_ROOTS": f"{td}:{t5}/bench:{scr}:{cd}:/opt/vllm-env",
               "P2_AUDIT_TRUSTED": f"{td}/runner.py:{td}/correct.py:{td}/correct_client.py",
               "P2_AUDIT_PROTECT_R": "/tests:/tmp:/logs:/app:/root:/opt/build",
               "P2_AUDIT_ALLOW_R": f"{scr}:{cd}" + (f":{master}" if master else "") + f":/app/hf:{os.path.dirname(os.path.dirname(py_real))}",
               "P2_AUDIT_TASKDIR": td}
        if os.path.isdir(NV_LIBS):  # Apptainer --nv: the host driver (libcuda) is bound here, not into the ld cache
            env["LD_LIBRARY_PATH"] = NV_LIBS
        env.update(kv(workload))
        PG.wipe_pycache([p for p in (venv["parent"], venv["cand"], venv["fix"], td, h, t5) if os.path.isdir(p)])
        cmd = ["taskset", "-c", cpus] + PG.sandbox(["bash", f"{td}/run.sh", out, run_mode], hide)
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
             "wall_s": round(end - start, 2), "rc": rc, "aborted": aborted, "max_compute_apps": None, "peak_mem_mib": peak,
             "total_mem_mib": total, "peak_frac": round(peak / total, 4) if total else None, "overlay": "",
             "extra_env": workload, "storage": "container", "venv_path": v, "hf_home": "/app/hf", "scratch": scr,
             "cache": cstate, "host": "container", "role": role, "mode": run_mode,
             "fd_hits": fd_hits, "phi_t": rd.marks, "sandbox": True}
        shutil.rmtree(scr, ignore_errors=True)
        if delcd:
            shutil.rmtree(delcd, ignore_errors=True)
        shutil.move(out, final); out = final
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        json.dump({"role": role, "mode": run_mode, "workload": workload, "storage": "container", "cache": cstate,
                   "fresh_venv": v, "audit": "1"}, open(os.path.join(out, "variant.json"), "w"))
        meta["runs"][tag] = m
        frozen[tag] = hash_dir(out)
        want = "correct.json" if run_mode == "correct" else "outputs.json"
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(out, want))
        print(f"[score] {tag:22s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB cache={cstate}", flush=True)
        save()
        return ok

    W = G.get("score_workload", ""); WW = G.get("warmup_workload", "")
    if mode == "smoke":
        plan = [("correct", "parent", "correct", "", False), ("sm_ab01_1_parent", "parent", "timed", W, False)]
    elif mode == "score":
        plan = [("correct", "cand", "correct", "", False),
                ("sc_warm00_1_parent", "parent", "timed", f"{W} {WW}", True), ("sc_warm00_2_cand", "cand", "timed", f"{W} {WW}", True)]
        for i in range(3):
            order = ("cand", "parent") if i % 2 == 0 else ("parent", "cand")
            for k, r in enumerate(order, 1):
                plan.append((f"sc_ab{i + 1:02d}_{k}_{r}", r, "timed", W, False))
    elif mode == "refcal":
        n = int(G.get("refcal_pairs", 5))
        plan = [("correct_ref1", "parent", "correct", "", False), ("correct_ref2", "parent", "correct", "", False),
                ("correct_fixc", "fix", "correct", "", False),
                ("outref", "parent", "timed", W, False), ("outreflp", "parent", "refout", W, False),
                ("cal_warm00_1_parent", "parent", "timed", f"{W} {WW}", True), ("cal_warm00_2_fix", "fix", "timed", f"{W} {WW}", True)]
        for i in range(n):  # pairs.py's schedule for --plan "ab:fix:parent:n,aa:parent:parent:n"
            order = ("fix", "parent") if i % 2 == 0 else ("parent", "fix")
            for k, r in enumerate(order, 1):
                plan.append((f"cal_ab{i + 1:02d}_{k}_{r}", r, "timed", W, False))
            for k, r in enumerate(("parent", "parent"), 1):
                plan.append((f"cal_aa{i + 1:02d}_{k}_{r}", r, "timed", W, False))
    else:
        sys.exit(f"bad mode {mode}")
    for tag, role, rm, wl, warm in plan:
        if not job(tag, role, rm, wl.strip(), warm):
            r = meta["runs"][tag]
            meta["fail"] = f"{tag}: rc={r.get('rc')} {r.get('aborted', '')}".strip()
            meta["fail_role"] = role; save(); return
    changed = [t for t, hsh in frozen.items() if hash_dir(os.path.join(runs, t)) != hsh]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
