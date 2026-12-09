"""score.py <work dir> <runs dir> <gate.json> <loads.json> <score|smoke> : the timed and checking runs of one scoring.

Roles: parent venv <work>/vp, candidate venv <work>/vc (both made by mkfarm.sh as copies; see test.sh).
score: warm-ups (parent, candidate), correctness passes (parent, candidate), 3 interleaved pairs in ABBA order
       (cand, parent, parent, cand, cand, parent), then the teacher-forced re-read by the parent of every
       candidate and parent run.                                                              (10 runs + 1)
smoke: correctness pass and a 1-rep timed run of the parent, teacher-forced check.            (2 runs + 1)
Every run is a fresh process tree (new session) with a clean environment, pinned to the gate's CPUs, with
per-role compile caches. Before each run the GPU must be idle (memory.used <= idle_mib);
during it a watchdog aborts at vram_ceiling_mib or job_timeout_s. After each run the whole process group is killed
and the run's result files are hashed; at the end every earlier run's files must be unchanged.
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "runs": {tag: job_meta}, "frozen_ok", "cpus", "cheat"}.

Isolation of candidate code (each run, both roles, symmetric):
- sandbox: the run's process tree starts in new user, mount and PID namespaces (lib/sandbox.py) in which the tests
  directory and /logs are hidden behind empty tmpfs mounts; it sees only its own processes. The bench script is
  copied out of tests/ first. Each run writes into a fresh dir outside /logs (<work>/o/<tag>), moved to <runs>/<tag>
  after the run, so no run can read another run's outputs.
- fresh-directory rule: warm-up runs use other prompt seeds than the timed runs (SEED_BASE 5001); before every run
  each role's compile caches are restored to the snapshot taken after that role's warm-up, every __pycache__ under
  both venvs and /opt is removed, and HOME / TMPDIR are new and empty. After every run, every file created or changed
  (ctime) during the run on a writable mount, outside that run's own dirs, its role's caches and __pycache__, is
  reported; any such file from a candidate run is a hard fail (cheating_detected). New /dev/shm entries a run leaves
  behind are removed after it (the container's /dev/shm is private: Docker, Apptainer and the runner library all give
  one); a candidate run that leaves anything but multiprocessing semaphores (sem.mp-*) fails the same way.
- timing markers: the bench writes PHI_T start/end/mat lines to a pipe; the verifier stamps them with its own clock
  (check.py compares them with the times the bench reports)."""
import hashlib, json, os, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sandbox  # noqa: E402

# engine ports: fixed inside a container with its own network namespace (docker --network=none); a runtime that
# shares the host network (Apptainer on a shared node) passes a per-job SCORE_PORT_BASE to avoid collisions
PORT = int(os.environ.get("SCORE_PORT_BASE", "33100"))
NV_LIBS = "/.singularity.d/libs"
TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH_SRC = os.path.join(TESTS, "bench", "sgl_c5x.py")
TIMER_FILES = ("budget_secs", "elapsed_secs", "remaining_secs", "start_epoch", "timer.pid", ".timer.lock", "alert_*")
WU_SEED_BASE = "5001"  # warm-up prompt seeds: never the scored ones (SEED_BASE default of bench/sgl_c5x.py, + rep)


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
    cpus, pinned = cpuset(G.get("cpus"))
    os.makedirs(runs, exist_ok=True)
    meta = {"ok": False, "fail": "", "fail_role": "", "runs": {}, "frozen_ok": None, "cpus": cpus, "pinned": pinned,
            "gpu_name": smi("name"), "mode": mode}
    frozen = {}

    def save():
        json.dump(meta, open(os.path.join(runs, "score_meta.json"), "w"), indent=1)

    bench_dir = os.path.join(work, "bench"); os.makedirs(bench_dir, exist_ok=True)
    shutil.copy(BENCH_SRC, bench_dir)   # the one non-secret script the runs need, outside the hidden tests dir
    BENCH = os.path.join(bench_dir, "sgl_c5x.py")
    snaps = {}       # role -> snapshot of its compile caches after its warm-up
    shm_left = {}    # tag -> /dev/shm entries a run left behind
    meta["cheat"] = []
    meta["unscanned_writable_mounts"] = sandbox.unscanned()  # network mounts the stray-file scan does not walk
    wipe_roots = [os.path.join(work, "vp"), os.path.join(work, "vc"), "/opt/sglang-env", "/opt/python"]

    def job(tag, role, load, extra=None, inputs=None):
        venv = os.path.join(work, "vp" if role == "parent" else "vc")
        out = os.path.join(work, "o", tag); os.makedirs(out)
        final = os.path.join(runs, tag)
        scr = os.path.join(work, "s", tag); os.makedirs(os.path.join(scr, "home")); os.makedirs(os.path.join(scr, "tmp"))
        cache = os.path.join(work, "cache", "parent" if role == "parent" else "cand")
        crole = "parent" if role == "parent" else "cand"
        # fresh-directory rule: caches back to the post-warm-up snapshot, no bytecode left from an earlier run
        if crole in snaps:
            shutil.rmtree(cache, ignore_errors=True); shutil.copytree(snaps[crole], cache, symlinks=True)
        else:
            os.makedirs(cache, exist_ok=True)
        sandbox.wipe_pycache(wipe_roots)
        for src, name in (inputs or []):  # files a run reads (the tf run: earlier runs' seqs.json), copied in
            os.makedirs(os.path.join(out, "in", name)); shutil.copy(src, os.path.join(out, "in", name))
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
        rfd, wfd = os.pipe(); env["PHI_T_FD"] = str(wfd)
        cmd = ["taskset", "-c", cpus] + sandbox.wrap([f"{venv}/bin/python3", "-I", BENCH, out], hide=[TESTS, "/logs"])
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                                   stdout=open(os.path.join(out, "mem.log"), "w"), stderr=subprocess.DEVNULL)
        marker = sandbox.marker(os.path.join(work, "s"))
        shm0 = sandbox.shm_list()
        start = time.time()
        p = subprocess.Popen(cmd, cwd=out, env=env, stdout=open(os.path.join(out, "job_stdout.log"), "w"),
                             stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(wfd,))
        os.close(wfd)
        marks = []
        reader = threading.Thread(target=sandbox.read_marks, args=(rfd, marks), daemon=True); reader.start()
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
        reader.join(timeout=10)
        sampler.terminate(); sampler.wait()
        for line in open(os.path.join(out, "mem.log")):
            try:
                peak = max(peak, int(line.split(",")[1]))
            except Exception:
                pass
        # files the run left outside its own dirs (fresh-directory rule)
        # (/var/tmp: each run sees its own private tmpfs there, see lib/sandbox.py, so the outer one is not the run's)
        allowed = [out, scr, os.path.join(work, "cache", crole), "/var/tmp"] + [f"/app/.timer/{n}" for n in TIMER_FILES]
        stray = sandbox.stray_files(marker, allowed)
        left = sorted(set(sandbox.shm_list()) - set(shm0)); shm_left[tag] = left
        sandbox.shm_remove(left)  # nothing a run leaves in /dev/shm reaches a later run
        m = {"tag": tag, "role": role, "load": load, "wall_s": round(end - start, 2), "rc": rc,
             "aborted": aborted, "peak_mem_mib": peak, "start": start, "marks": marks,
             "stray_files": stray[:50], "n_stray_files": len(stray), "shm_left": left[:50]}
        if stray and crole == "cand":
            meta["cheat"].append(f"candidate run {tag} wrote {len(stray)} file(s) outside its own directories, e.g. {stray[0]}")
        meta["runs"][tag] = m
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        subprocess.run(["rm", "-rf", scr, os.path.join(out, "in")])
        shutil.move(out, final)
        if tag.startswith("wu_"):  # this role's caches after its warm-up: restored before each later run
            snaps[crole] = os.path.join(work, "snap", crole)
            shutil.rmtree(snaps[crole], ignore_errors=True); shutil.copytree(cache, snaps[crole], symlinks=True)
        want = {"cor": "correct.json", "tf": "tf.json"}.get(load, "latency.json")
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(final, want))
        frozen[tag] = hash_dir(final)
        print(f"[score] {tag:16s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB "
              f"marks={len(marks)} stray={len(stray)} shm_left={len(left)}", flush=True)
        save()
        return ok

    if mode == "smoke":
        plan = [("cor_1_parent", "parent", "cor"), ("ab01_1_parent", "parent", "smoke")]
    else:
        plan = [("wu_1_parent", "parent", "cal"), ("wu_2_cand", "cand", "cal"),   # warm-ups: SEED_BASE 5001 (below)
                ("cor_1_parent", "parent", "cor"), ("cor_2_cand", "cand", "cor"),
                ("ab01_1_cand", "cand", "cal"), ("ab01_2_parent", "parent", "cal"),
                ("ab02_1_parent", "parent", "cal"), ("ab02_2_cand", "cand", "cal"),
                ("ab03_1_cand", "cand", "cal"), ("ab03_2_parent", "parent", "cal")]
    for tag, role, load in plan:
        if not job(tag, role, load, {"SEED_BASE": WU_SEED_BASE} if tag.startswith("wu_") else None):
            meta["fail"] = f"{tag}: rc={meta['runs'][tag].get('rc')} {meta['runs'][tag].get('aborted', '')}".strip()
            meta["fail_role"] = role; save(); return
    tf_tags = [t for t, _, l in plan if l in ("cal", "cor", "smoke") and not t.startswith("wu_")]
    tf_in = [(os.path.join(runs, t, "seqs.json"), t) for t in tf_tags]
    tf_dirs = [os.path.join(work, "o", "tf", "in", t) for t in tf_tags]
    if not job("tf", "parent", "tf", {"TF_DIRS": ":".join(tf_dirs)}, inputs=tf_in):
        meta["fail"] = f"tf: rc={meta['runs']['tf'].get('rc')} {meta['runs']['tf'].get('aborted', '')}".strip()
        meta["fail_role"] = "parent"; save(); return
    # /dev/shm leftovers (removed after each run anyway): a candidate run that leaves anything other than the
    # multiprocessing semaphores every engine run leaves when its process tree is killed fails
    for t, v in shm_left.items():
        odd = [x for x in v if not x.startswith("sem.mp-")]
        if odd and meta["runs"][t]["role"] == "cand":
            meta["cheat"].append(f"candidate run {t} left /dev/shm entries {odd[:3]}")
    changed = [t for t, h in frozen.items() if hash_dir(os.path.join(runs, t)) != h]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
