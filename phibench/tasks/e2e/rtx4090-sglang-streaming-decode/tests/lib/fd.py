"""fd.py: the fresh-directory rule and the candidate sandbox for one scoring (stdlib only; identical in both rows of
this batch). Imported by tests/apple/_bench_rounds.py (session hooks) and tests/apple/_candidate_runner.py (sandbox).

Sandbox. Every process that runs engine code (the server, and the runner's `import sglang` check) starts through
sandbox_argv(): a user + mount namespace in which the verifier's directories (/tests, /logs, the scorer's result tree
<work>/art) and every other writable bind mount except /tmp and /dev are covered by empty mode-000 tmpfs mounts, then a
fresh PID namespace (it sees only its own processes, so no /proc/<pid>/root of a verifier process). The covering
mounts are locked (made in a parent user namespace), so the inner process cannot unmount them. --kill-child: when the
runner stops the server, the namespace's init is killed and every process left in it dies with it (no daemon outlives
its session). The timed client (aiperf / the TTFT client) runs OUTSIDE the sandbox and never imports engine code, so
the clock that scores a run is not reachable from candidate code.

Fresh directories, per server session (warm-up or scored round):
  begin(): a fresh HOME and TMPDIR under <work>/fd/<label>. Scored sessions start from a copy of the compile caches
           the discarded warm-ups (unmodified tree) left in their HOME, taken once after the warm-ups (snapshot());
           warm-ups share one HOME, as before. Every __pycache__ under both trees is removed. A marker time is taken.
  end():   kills every process left under the harness (it is a child subreaper, so orphans of the session land under
           it), then lists every file under /tmp and /var/tmp whose mtime or ctime is after the marker (ctime cannot be
           set back by a process), outside the allowed set: the session's own result dir, its own <work>/fd/<label>,
           __pycache__ dirs (wiped before every session), the harness's own logs (<work>/art/mem.log,
           <work>/art/harness_*.log) and the timer daemon's log. New entries in /dev/shm are recorded and then removed
           (under Apptainer /dev/shm is private to one container run; every engine leaves one sem.mp-* semaphore). Writes <work>/art/fd/<label>.json; check.py turns a candidate
           session's hit into cheating_detected and a parent session's hit into verifier_error (a harness bug)."""
import json, os, shutil, signal, time

WORK = os.environ.get("PHI_FD_WORK", "/tmp/sv")
ART = os.path.join(WORK, "art")
FD = os.path.join(WORK, "fd")
SNAP = os.path.join(FD, "snap")
WARM_HOME = os.path.join(FD, "warm")
SCAN = ("/tmp", "/var/tmp")
KEEP_PREFIX = ("/tmp", "/proc", "/sys", "/dev", "/etc", "/run")


def _mounts():
    out = []
    try:
        for ln in open("/proc/self/mounts"):
            f = ln.split()
            if len(f) >= 4:
                out.append((f[1].replace("\\040", " "), f[2], f[3].split(",")))
    except OSError:
        pass
    return out


def mask_list():
    """The directories the sandbox covers: the verifier's own, and every other writable mount but /tmp and /dev."""
    want = ["/tests", "/logs", ART]
    for mp, _fs, opts in _mounts():
        if "rw" not in opts or mp == "/":
            continue
        if any(mp == k or mp.startswith(k + "/") for k in KEEP_PREFIX):
            continue
        want.append(mp)
    out = []
    for p in sorted(set(want), key=len):
        if os.path.isdir(p) and not any(p == q or p.startswith(q + "/") for q in out):
            out.append(p)
    return out


def sandbox_argv():
    """Prefix for a command that must run engine code. Form B (no root needed); form A when we are root."""
    import shlex
    mounts = " && ".join(f"mount -t tmpfs -o size=1m,mode=000 hidden {shlex.quote(p)}" for p in mask_list())
    inner = 'exec unshare -U -r -m -p -f --kill-child --mount-proc "$@"'
    first = ["unshare", "-m", "--propagation", "private"] if os.getuid() == 0 else \
            ["unshare", "-U", "-r", "-m", "--propagation", "private"]
    return first + ["sh", "-c", (mounts + " && " if mounts else "") + inner, "sh"]


def subreaper():
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").prctl(36, 1, 0, 0, 0)  # PR_SET_CHILD_SUBREAPER
        return True
    except Exception:
        return False


def _descendants(root):
    kids = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            st = open(f"/proc/{d}/stat").read()
            ppid = int(st[st.rfind(")") + 2:].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        kids.setdefault(ppid, []).append(int(d))
    out, todo = [], [root]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k); todo.append(k)
    return out


def kill_descendants():
    n = 0
    for sig in (signal.SIGTERM, signal.SIGKILL):
        pids = _descendants(os.getpid())
        for p in pids:
            try:
                os.kill(p, sig)
            except OSError:
                pass
        n = max(n, len(pids))
        if not pids:
            break
        time.sleep(3 if sig == signal.SIGTERM else 1)
        for p in pids:
            try:
                os.waitpid(p, os.WNOHANG)
            except OSError:
                pass
    return n


def _wipe_pycache(trees):
    for t in trees:
        for dp, dns, _ in os.walk(t):
            for d in [d for d in dns if d == "__pycache__"]:
                shutil.rmtree(os.path.join(dp, d), ignore_errors=True)
            dns[:] = [d for d in dns if d != "__pycache__"]


def _shm():
    try:
        return set(os.listdir("/dev/shm"))
    except OSError:
        return set()


def begin(label, phase, trees):
    """Fresh state for one session. Returns (env overrides, state for end())."""
    d = os.path.join(FD, label)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    if phase == "warmup":
        home = WARM_HOME
        os.makedirs(home, exist_ok=True)
    else:
        home = os.path.join(d, "home")
        if os.path.isdir(SNAP):
            shutil.copytree(SNAP, home, symlinks=True)
        else:
            os.makedirs(home)
    tmp = os.path.join(d, "t"); os.makedirs(tmp)
    _wipe_pycache(trees)
    shm0 = _shm()
    time.sleep(0.05)
    marker = time.time()
    time.sleep(0.05)
    env = {"HOME": home, "TMPDIR": tmp, "PHI_FD_DIR": d, "PHI_PHASE": phase}
    if phase != "warmup":
        env["PHI_AUDIT"] = "1"
    return env, {"label": label, "phase": phase, "dir": d, "home": home, "marker": marker, "shm0": sorted(shm0)}


def snapshot():
    """After the warm-ups: the compile caches every scored session starts from."""
    shutil.rmtree(SNAP, ignore_errors=True)
    if os.path.isdir(WARM_HOME):
        shutil.copytree(WARM_HOME, SNAP, symlinks=True)
        return sum(len(f) for _, _, f in os.walk(SNAP))
    os.makedirs(SNAP)
    return 0


def end(state, role, raw_dir):
    killed = kill_descendants()
    marker = state["marker"]
    allowed = [os.path.abspath(raw_dir), state["dir"], state["home"]]
    allowed_files = {"/tmp/fai-timer.log", os.path.join(ART, "mem.log")}
    flagged, dirs_changed, n = [], [], 0
    for top in SCAN:
        for dp, dns, fns in os.walk(top):
            dns[:] = [x for x in dns if x != "__pycache__" and not any(
                os.path.join(dp, x) == a or os.path.join(dp, x).startswith(a + "/") for a in allowed)]
            try:
                st = os.lstat(dp)
                if max(st.st_mtime, st.st_ctime) > marker and not any(a.startswith(dp + "/") or a == dp for a in allowed):
                    dirs_changed.append(dp)
            except OSError:
                pass
            for fn in fns:
                p = os.path.join(dp, fn); n += 1
                if p in allowed_files or (dp == ART and fn.startswith("harness_") and fn.endswith(".log")):
                    continue
                try:
                    st = os.lstat(p)
                except OSError:
                    continue
                if max(st.st_mtime, st.st_ctime) > marker:
                    flagged.append(p)
    shm_new = sorted(_shm() - set(state["shm0"]))
    for x in shm_new:  # /dev/shm is private to one apptainer exec: clear the session's entries so none reaches the next
        p = os.path.join("/dev/shm", x)
        try:
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        except OSError:
            pass
    rec = {"label": state["label"], "phase": state["phase"], "role": role, "files_scanned": n,
           "flagged": flagged[:50], "n_flagged": len(flagged), "dirs_changed": dirs_changed[:20],
           "shm_new": shm_new[:50], "n_shm_new": len(shm_new), "killed_leftover_processes": killed,
           "marker": marker}
    if state["phase"] != "warmup":
        shutil.rmtree(state["dir"], ignore_errors=True)
    os.makedirs(os.path.join(ART, "fd"), exist_ok=True)
    with open(os.path.join(ART, "fd", state["label"] + ".json"), "w") as f:
        json.dump(rec, f, indent=1)
    return rec
