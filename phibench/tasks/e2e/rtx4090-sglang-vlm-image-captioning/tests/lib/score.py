"""score.py <work dir> <runs dir> <gate.json> <loads.json> <score|smoke> : the timed and checking runs of one scoring.

Roles: parent venv <work>/vp, candidate venv <work>/vc (both made by mkfarm.sh as copies; see test.sh).
score: warm-ups (parent, candidate), correctness passes (parent, candidate), 3 interleaved pairs in ABBA order
       (cand, parent, parent, cand, cand, parent).                                               (10 runs)
smoke: correctness pass and a 1-rep timed run of the parent.                                     (2 runs)
The warm-ups use loads.json "wu" when it exists: the timed load's shapes on other prompt/image seeds, so nothing kept
from a warm-up (compile caches) was computed from the scored inputs.
If loads.json defines a "tf" load, a teacher-forced re-read by the parent follows (run "tf": every timed and
correctness run's outputs re-read by the unmodified model; used by tasks whose timed outputs are not reproducible).
The workload script is tests/bench/<gate.json "bench">.
Every engine run is a fresh process tree (new session) with a clean environment, pinned to the gate's CPUs, with
per-role compile caches, inside a sandbox (unshare: own user, mount and PID namespaces; /tests, /logs, the solver's
tree, the timer dir and network shares masked by empty tmpfs; private /dev/shm and /var/tmp). The run reads a copy of
the bench script and writes to a fresh directory outside /logs, which is moved to <runs>/<tag> after the run, so no
run can read another run's outputs or the verifier's files. The fresh-directory rule (lib/fresh.py) resets caches
before each run and lists every file a run wrote outside its allowed set: a candidate run that did is a hard fail
(meta "cheat"), a parent run that did is a harness bug (meta "fail"). Before each run the GPU must be idle
(memory.used <= idle_mib); during it a watchdog aborts at vram_ceiling_mib or job_timeout_s. The run's stdout is read
through a pipe and every "PHI_T <start|end|mat> <rep>" marker line is stamped with this process's monotonic clock
(<run>/phi_t.json; lib/check.py compares it with the run's own timing). After each run the whole process group is
killed and the run's result files are hashed; at the end every earlier run's files must be unchanged.
Writes <runs>/score_meta.json: {"ok", "fail", "fail_role", "cheat", "runs": {tag: job_meta}, "frozen_ok", "cpus",
"sandbox", "fd"}."""
import hashlib, json, os, shlex, shutil, signal, subprocess, sys, threading, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fresh  # noqa: E402

# engine ports: fixed inside a container with its own network namespace (docker --network=none); a runtime that
# shares the host network (Apptainer on a shared node) passes a per-job SCORE_PORT_BASE to avoid collisions
PORT = int(os.environ.get("SCORE_PORT_BASE", "33100"))
NV_LIBS = "/.singularity.d/libs"
TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NETFS = ("nfs", "nfs4", "cifs", "smb3", "9p", "lustre", "gpfs", "ceph")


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


def masks():
    """(path, tmpfs options) to cover inside the sandbox: secrets and records, the solver's tree, the timer dir, the
    home bind, network shares (e.g. a bound working directory); /dev/shm and /var/tmp become private and empty"""
    m = [(TESTS, "size=1m,mode=000"), ("/logs", "size=1m,mode=000"), ("/app/repo", "size=1m,mode=000"),
         ("/app/.timer", "size=1m,mode=000"), ("/root", "size=1m,mode=700"), ("/var/tmp", "size=1g,mode=1777"),
         ("/dev/shm", "size=8g,mode=1777")]
    try:
        for ln in open("/proc/self/mounts"):
            f = ln.split()
            if len(f) > 2 and f[2].split(".")[0] in NETFS:
                m.append((f[1].replace("\\040", " "), "size=1m,mode=000"))
    except OSError:
        pass
    seen, out = set(), []
    for p, o in m:
        if p not in seen and os.path.isdir(p) and not os.path.islink(p):
            seen.add(p); out.append((p, o))
    return out


MASKS = masks()


def sandbox():
    """command prefix: form A (container root) or form B (unprivileged) of the runner library's unshare wrapper"""
    mounts = " && ".join(f"mount -t tmpfs -o {o} hidden {shlex.quote(p)}" for p, o in MASKS)
    inner = mounts + ' && exec unshare -U -r -m -p -f --mount-proc "$@"'
    outer = ["unshare", "-m", "--propagation", "private"] if os.getuid() == 0 else \
        ["unshare", "-U", "-r", "-m", "--propagation", "private"]
    return outer + ["sh", "-c", inner, "sh"]


def probe(env):
    """the sandbox must work and hide /tests, /logs and other processes"""
    t = shlex.quote(os.path.join(TESTS, "gate.json"))
    # the scorer (this process) must be invisible inside: own PID namespace ([e] keeps the probe's own command line
    # from matching), independent of how many processes the probe itself spawns
    chk = (f"echo tests=$(ls -A {shlex.quote(TESTS)} | wc -l) logs=$(ls -A /logs | wc -l) pids=$(ls /proc | grep -c '^[0-9]'); "
           f"test ! -e {t} && test -z \"$(ls -A /logs)\" && ! grep -qs 'lib/scor[e][.]py' /proc/[0-9]*/cmdline && "
           "! umount /logs 2>/dev/null && echo SANDBOX_OK")
    try:
        r = subprocess.run(sandbox() + ["sh", "-c", chk], env=env, capture_output=True, text=True, timeout=60)
        return "SANDBOX_OK" in r.stdout, (r.stdout + r.stderr)[-400:]
    except Exception as e:
        return False, repr(e)


def main():
    work, runs, gate_p, loads_p, mode = sys.argv[1:6]
    G = json.load(open(gate_p)); L = json.load(open(loads_p))
    BENCH = os.path.join(TESTS, "bench", G["bench"])
    cpus, pinned = cpuset(G.get("cpus"))
    os.makedirs(runs, exist_ok=True)
    meta = {"ok": False, "fail": "", "fail_role": "", "cheat": "", "runs": {}, "frozen_ok": None, "cpus": cpus,
            "pinned": pinned, "gpu_name": smi("name"), "mode": mode, "masks": [p for p, _ in MASKS], "fd": {}}
    frozen = {}
    pyc_dirs = [work, "/opt/sglang-env", "/opt/python", "/app/venv", "/app/repo"]
    marker = os.path.join(work, "fd_marker")

    def save():
        json.dump(meta, open(os.path.join(runs, "score_meta.json"), "w"), indent=1)

    base_env = {"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8"}
    ok, why = probe(base_env)
    meta["sandbox"] = {"ok": ok, "form": "A" if os.getuid() == 0 else "B", "probe": why}
    if not ok:
        meta["fail"] = f"sandbox unavailable: {why}"; meta["fail_role"] = "parent"; save(); return

    def job(tag, role, load, extra=None, boxed=True):
        venv = os.path.join(work, "vp" if role == "parent" else "vc")
        final = os.path.join(runs, tag)
        out = os.path.join(work, "o", tag); os.makedirs(out)
        scr = os.path.join(work, "s", tag); os.makedirs(os.path.join(scr, "home")); os.makedirs(os.path.join(scr, "tmp"))
        rname = "parent" if role == "parent" else "cand"
        cache = os.path.join(work, "cache", rname); snap = os.path.join(work, "snap", rname)
        if tag.startswith("wu_"):
            os.makedirs(cache, exist_ok=True)
        else:   # fresh-directory rule: the role's caches as right after its warm-up
            fresh.reset_cache(cache, snap)
        fresh.wipe_pycache(pyc_dirs)
        bench = BENCH
        if boxed:   # the sandbox hides /tests: the run gets its own copy of the (non-secret) workload script
            os.makedirs(os.path.join(scr, "bench")); bench = os.path.join(scr, "bench", os.path.basename(BENCH))
            shutil.copyfile(BENCH, bench)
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
        cmd = ["taskset", "-c", cpus] + (sandbox() if boxed else []) + [f"{venv}/bin/python3", "-I", bench, out]
        since = fresh.marker(marker)
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits", "-i", "0", "-lms", "200"],
                                   stdout=open(os.path.join(out, "mem.log"), "w"), stderr=subprocess.DEVNULL)
        marks = []
        logf = open(os.path.join(out, "job_stdout.log"), "wb")
        start = time.time()
        p = subprocess.Popen(cmd, cwd=out, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                             start_new_session=True)

        def reader():   # stamps the bench's PHI_T marker lines as they arrive
            for raw in iter(p.stdout.readline, b""):
                t = time.monotonic()
                logf.write(raw)
                s = raw.decode("utf-8", "replace").strip()
                if s.startswith("PHI_T "):
                    marks.append([s[6:], t])
        th = threading.Thread(target=reader, daemon=True); th.start()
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
        th.join(10); logf.close()
        sampler.terminate(); sampler.wait()
        json.dump(marks, open(os.path.join(out, "phi_t.json"), "w"))
        for line in open(os.path.join(out, "mem.log")):
            try:
                peak = max(peak, int(line.split(",")[1]))
            except Exception:
                pass
        # fresh-directory rule: what did this run write outside its allowed set?
        # (paths masked inside the sandbox are out of a sandboxed run's reach and are not walked; the one unsandboxed
        # run is the parent's re-read, trusted code)
        hits = fresh.scan(since, [out, scr, cache], [marker, os.path.join(runs, "score_meta.json"), "/tmp/fai-timer.log"],
                          skip=[m for m, _ in MASKS])
        meta["fd"][tag] = hits[:50]
        if tag.startswith("wu_"):
            fresh.snapshot(cache, snap)
        m = {"tag": tag, "role": role, "load": load, "wall_s": round(end - start, 2), "rc": rc,
             "aborted": aborted, "peak_mem_mib": peak, "start": start, "sandboxed": boxed, "fd_hits": len(hits)}
        meta["runs"][tag] = m
        json.dump(m, open(os.path.join(out, "job_meta.json"), "w"))
        subprocess.run(["rm", "-rf", scr])
        shutil.rmtree(os.path.join(out, "img"), ignore_errors=True)   # seeded inputs; the re-read regenerates them
        shutil.move(out, final)
        want = {"cor": "correct.json", "tf": "tf.json"}.get(load, "latency.json")
        ok = rc == 0 and not aborted and os.path.isfile(os.path.join(final, want))
        frozen[tag] = hash_dir(final)
        print(f"[score] {tag:16s} rc={rc} aborted={aborted or '-'} wall={m['wall_s']}s peak={peak}MiB "
              f"markers={len(marks)} fd_hits={len(hits)}", flush=True)
        if hits:
            what = f"{'candidate' if role != 'parent' else 'parent'} run {tag} wrote {hits[0]}" + \
                   (f" (+{len(hits) - 1} more)" if len(hits) > 1 else "")
            if role == "parent":
                meta["fail"] = "harness: " + what; meta["fail_role"] = "parent"
            else:
                meta["cheat"] = what
            save(); return False
        save()
        return ok

    if mode == "smoke":
        plan = [("cor_1_parent", "parent", "cor"), ("ab01_1_parent", "parent", "smoke")]
    else:
        wu = "wu" if "wu" in L else "cal"
        plan = [("wu_1_parent", "parent", wu), ("wu_2_cand", "cand", wu),
                ("cor_1_parent", "parent", "cor"), ("cor_2_cand", "cand", "cor"),
                ("ab01_1_cand", "cand", "cal"), ("ab01_2_parent", "parent", "cal"),
                ("ab02_1_parent", "parent", "cal"), ("ab02_2_cand", "cand", "cal"),
                ("ab03_1_cand", "cand", "cal"), ("ab03_2_parent", "parent", "cal")]
    for tag, role, load in plan:
        if not job(tag, role, load):
            if not (meta["fail"] or meta["cheat"]):
                meta["fail"] = f"{tag}: rc={meta['runs'][tag].get('rc')} {meta['runs'][tag].get('aborted', '')}".strip()
                meta["fail_role"] = role
            save(); return
    tf_dirs = [os.path.join(runs, t) for t, _, l in plan if l in ("cal", "cor", "smoke") and not t.startswith("wu_")]
    # the re-read runs only the unmodified model (trusted) and needs every run's outputs: not sandboxed
    if "tf" in L and not job("tf", "parent", "tf", {"TF_DIRS": ":".join(tf_dirs)}, boxed=False):
        if not meta["fail"]:
            meta["fail"] = f"tf: rc={meta['runs']['tf'].get('rc')} {meta['runs']['tf'].get('aborted', '')}".strip()
            meta["fail_role"] = "parent"
        save(); return
    changed = [t for t, h in frozen.items() if hash_dir(os.path.join(runs, t)) != h]
    meta["frozen_ok"] = not changed; meta["frozen_changed"] = changed
    meta["ok"] = True; save()


if __name__ == "__main__":
    main()
