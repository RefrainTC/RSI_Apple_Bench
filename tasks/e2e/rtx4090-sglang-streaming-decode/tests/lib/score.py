"""score.py <work dir> <tests dir> <gate.json> <loads.json> <score|smoke> : run Apple's harness for one scoring.

<work>/ws holds baseline_repo (the unmodified tree) and repo (the candidate), both built by candidate.py.
score: tests/apple/_bench_rounds.py with the arguments of Apple's tests/test.sh (tests/loads.json "bench_rounds":
       discarded warm-up servers on the unmodified tree, then 2 rounds that alternate the two trees, one server per tree
       per round over every workload point), then tests/apple/verify_regression_real.py (outputs, guards, metrics).
smoke: one server session of the unmodified tree over every point (tests/apple/_candidate_runner.py), never a score.
Every process runs in a clean environment (offline, the trusted venv, HOME/TMPDIR under <work>, the GPU as device 0,
a per-job port from SCORE_PORT_BASE) carrying a unique tag; at the end, and on a timeout, every process still carrying
the tag is killed. Before the start the GPU must be idle. While it runs, a sampler records the GPU's memory, and each
finished server session's JSON result files are hashed (a session is finished when the next one starts or the harness
exits); at the end they must be unchanged (a later session, candidate code
included, cannot rewrite an earlier one). Writes <work>/art/score_meta.json:
  {"ok", "fail", "fail_role", "frozen_ok", "frozen_changed", "peak_mem_mib", "wall_s", "rcs", "gpu_name", "mode"}."""
import glob, hashlib, json, os, shutil, signal, subprocess, sys, time, uuid

NV_LIBS = "/.singularity.d/libs"
VPY = "/opt/venv/bin/python3"
PORT = int(os.environ.get("SCORE_PORT_BASE", "33100"))
SKIP = ("_round_metrics.json", "_baseline_metrics.json")


def smi(q):
    r = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", "0"],
                       capture_output=True, text=True, timeout=30)
    return r.stdout.strip()


def tagged(tag):
    pids = []
    for d in os.listdir("/proc"):
        if not d.isdigit() or int(d) == os.getpid():
            continue
        try:
            with open(f"/proc/{d}/environ", "rb") as f:
                if f"PHI_SCORE_TAG={tag}".encode() in f.read().split(b"\0"):
                    pids.append(int(d))
        except OSError:
            pass
    return pids


def kill_tagged(tag):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = tagged(tag)
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        if pids:
            time.sleep(5 if sig == signal.SIGTERM else 1)
    return len(tagged(tag))


def hash_files(d):
    out = {}
    for dp, _, fns in os.walk(d):
        for fn in fns:
            if fn in SKIP or not fn.endswith(".json"):   # result files only: _runner.log grows after the manifest
                continue
            p = os.path.join(dp, fn)
            try:
                with open(p, "rb") as f:
                    out[os.path.relpath(p, d)] = hashlib.sha256(f.read()).hexdigest()
            except OSError:
                out[os.path.relpath(p, d)] = "unreadable"
    return out


def main():
    work, tests, gate_p, loads_p, mode = sys.argv[1:6]
    G = json.load(open(gate_p)); L = json.load(open(loads_p))
    A = os.path.join(tests, "apple"); ws = os.path.join(work, "ws"); art = os.path.join(work, "art")
    home, tmp = os.path.join(work, "home"), os.path.join(work, "t")
    for d in (art, home, tmp):
        os.makedirs(d, exist_ok=True)
    tag = uuid.uuid4().hex
    shutil.rmtree(os.path.join(work, "fd"), ignore_errors=True)  # [verifier edit 3] tests/lib/fd.py's session dirs
    env = {"HOME": home, "TMPDIR": tmp, "USER": "root", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "PATH": "/opt/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin", "VIRTUAL_ENV": "/opt/venv",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1",
           "CUDA_HOME": "/usr/local/cuda", "CUDA_VISIBLE_DEVICES": "0", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
           "TORCH_CUDA_ARCH_LIST": "8.9", "PYTHONUNBUFFERED": "1", "TERM": "dumb", "SHELL": "/bin/bash",
           "INFB_WORKSPACE": ws, "INFB_VLLM_PYTHON": VPY, "INFB_VENV": "/opt/venv", "INFB_MODEL_PATH": "/app/model",
           "INFB_AIPERF_BIN": "/opt/aiperf-venv/bin/aiperf", "INFB_SOURCE_TASK_DIR": A,
           "INFB_EXTRA_SERVE_ARGS": G["serve_args"], G["port_env"]: str(PORT), "PHI_SCORE_TAG": tag,
           "PHI_FD_WORK": work}
    if os.path.isdir(NV_LIBS):  # Apptainer --nv binds the host driver here, not into the loader cache
        env["LD_LIBRARY_PATH"] = NV_LIBS
    seed = (L.get(mode) or {}).get("seed")
    if seed:
        env["INFB_BENCH_SEED"] = str(seed)
    meta = {"ok": False, "fail": "", "fail_role": "", "frozen_ok": None, "frozen_changed": [], "peak_mem_mib": 0,
            "wall_s": None, "rcs": [], "gpu_name": smi("name"), "mode": mode, "port": PORT}
    save = lambda: json.dump(meta, open(os.path.join(art, "score_meta.json"), "w"), indent=1)
    t0 = time.time()
    while int(smi("memory.used") or 0) > G["idle_mib"]:
        if time.time() - t0 > 180:
            meta["fail"] = f"gpu_busy({smi('memory.used')}MiB>{G['idle_mib']})"; meta["fail_role"] = "parent"; save(); return
        time.sleep(5)
    if mode == "smoke":
        r = L["smoke"]["runner"]
        cmds = [[VPY, "-I", os.path.join(A, "_candidate_runner.py"), r[0], "--repo", os.path.join(ws, "baseline_repo"),
                 "--raw-dir", os.path.join(art, "smoke", "raw")] + r[1:]]
    else:
        cmds = [[VPY, "-I", os.path.join(A, "_bench_rounds.py"), "--pristine", os.path.join(ws, "baseline_repo"),
                 "--candidate", os.path.join(ws, "repo"), "--artifacts", art] + L["score"]["bench_rounds"],
                [VPY, "-I", os.path.join(A, "verify_regression_real.py"), "--workspace", ws, "--tests-dir", A,
                 "--reward", os.path.join(art, "apple_reward.json"), "--metrics", os.path.join(art, "metrics.json"),
                 "--raw-dir", os.path.join(art, "raw")]]
        if G["family"] == "st":  # [verifier edit 3] the output audit's texts under the reference model, servers down
            cmds.append([VPY, "-I", os.path.join(tests, "lib", "audit_nll.py"), art, "/app/model"])
    sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits", "-i", "0", "-lms", "500"],
                               stdout=open(os.path.join(art, "mem.log"), "w"), stderr=subprocess.DEVNULL)
    frozen, seen = {}, []

    def freeze(final=False):
        # Sessions run one after another, each in its own raw/ directory created when it starts. A session is finished
        # when the next one's directory appears (or, for the last, when the harness exits); only then is it hashed.
        # (A session's manifest is not a finish signal: the multimodal runner writes the anchor's manifest at the
        # session's top level mid-session and rewrites it at the end.)
        for d in sorted(glob.glob(os.path.join(art, "warmup", "*", "raw")) + glob.glob(os.path.join(art, "rounds", "*", "*", "raw")),
                        key=os.path.getctime):
            if d not in seen:
                seen.append(d)
        for d in (seen if final else seen[:-1]):
            if d not in frozen:
                frozen[d] = hash_files(d)

    start = time.time(); deadline = start + G["job_timeout_s"]
    for i, cmd in enumerate(cmds):
        log = open(os.path.join(art, f"harness_{i}.log"), "w")
        p = subprocess.Popen(cmd, cwd=tmp, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        while p.poll() is None:
            time.sleep(3)
            freeze()
            if time.time() > deadline:
                meta["fail"] = f"timeout after {G['job_timeout_s']} s"; meta["fail_role"] = "parent"
                break
        if p.poll() is None:
            kill_tagged(tag)
        meta["rcs"].append(p.wait())
        freeze(final=True)
        if meta["fail"]:
            break
    meta["wall_s"] = round(time.time() - start, 1)
    left = kill_tagged(tag)
    sampler.terminate(); sampler.wait()
    for line in open(os.path.join(art, "mem.log")):
        try:
            meta["peak_mem_mib"] = max(meta["peak_mem_mib"], int(line.split(",")[1]))
        except (IndexError, ValueError):
            pass
    changed, changed_files = [], []
    for d, h in frozen.items():
        now = hash_files(d)
        bad = [k for k, v in h.items() if now.get(k) != v]
        if bad:
            changed.append(os.path.relpath(d, art)); changed_files += [os.path.relpath(os.path.join(d, k), art) for k in bad]
    meta["frozen_changed_files"] = changed_files[:50]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed; meta["frozen_sessions"] = len(frozen)
    meta["leftover_processes"] = left
    if not meta["fail"]:
        meta["ok"] = True
    save()
    print(f"[score] mode={mode} wall={meta['wall_s']}s peak={meta['peak_mem_mib']}MiB rcs={meta['rcs']} "
          f"frozen_ok={meta['frozen_ok']} ({len(frozen)} sessions) fail={meta['fail'] or '-'}", flush=True)


if __name__ == "__main__":
    main()
