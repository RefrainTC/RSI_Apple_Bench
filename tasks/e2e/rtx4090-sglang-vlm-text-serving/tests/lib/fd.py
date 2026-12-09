"""fd.py : the fresh-directory rule for score.py (stdlib only; imported by score.py, never run by candidate code).

Goal: nothing that one engine run writes can be read by a later run of the same scoring, and no run can leave a
process, a file or an IPC object behind. Symmetric for parent and candidate runs; nothing timed changes.
  before every run  restore the role's compile caches to the snapshot taken right after that role's warm-up run
                    (prepare); remove every __pycache__ under both venvs (and /opt if writable); note the processes,
                    /dev/shm + /dev/mqueue entries and SysV IPC ids that exist; then a marker (time stamp).
  after every run   (process group already killed) kill and report any process of this job that the run left
                    (leftover_procs); list every path under a writable mount whose ctime is newer than the marker,
                    outside the allowed set (scan); in the run's own result dir accept only the result files the
                    workload writes (own_dir); report new /dev/shm, /dev/mqueue entries and SysV IPC ids (shared_left).
ctime, not mtime: a process cannot set ctime back. /dev/shm is never deleted from (under Apptainer it is the host's).
On a non-root runtime only paths owned by our own uid count (other users' files on host-shared mounts are noise)."""
import json, os, re, shutil, signal, time

SKIP = ("/proc", "/sys", "/dev")
NET_FS = {"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "lustre", "gpfs", "beegfs", "ceph"}
BENIGN_SHM = ("sem.mp-",)  # the multiprocessing semaphore every engine run (parent too) leaves when its tree is killed
SHARED = ("/dev/mqueue",)  # /dev/shm: see shm() / shared_left()
OWN_FILES = {"latency.json", "settings.json", "correct.json", "correct_batch.json", "seqs.json", "tf.json",
             "job_stdout.log"}
# latency.json is rewritten with only these keys (numbers, lists of numbers, 16-32 hex digests): nothing else written
# by the run's process survives into a file that later runs could read
LAT_KEYS = {"startup_s", "warm_s", "per_rep_s", "median_s", "metric_s", "out_tokens_per_rep", "out_sha_per_rep",
            "turn1_per_rep_s", "out_tokens_turn1_per_rep", "sha_turn1_per_rep", "sha_turn2_per_rep",
            "cached_tokens_turn2_mean", "N", "IN", "OL", "REPS", "LOGPROB", "MT", "NEW", "OL2", "IMG"}
HEX = re.compile(r"^[0-9a-f]{16,32}$")


def _clean(v):
    if isinstance(v, bool) or v is None or isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        return v if HEX.match(v) else "invalid"
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return "invalid"
UID = os.getuid()


def _mounts():
    out = []
    try:
        for line in open("/proc/self/mounts"):
            f = line.split()
            mp = f[1].replace("\\040", " ")
            out.append((mp, "ro" in f[3].split(","), f[2]))
    except OSError:
        out.append(("/", False, ""))
    return out


def unscanned():
    """writable network mounts the runtime added (e.g. a home bound as the job's working directory): too large to
    walk; score.py hides them from the runs instead, and they are recorded"""
    return sorted({m for m, ro, fs in _mounts() if fs in NET_FS and not ro})


def _under(p, root):
    return p == root or p.startswith(root.rstrip("/") + "/")


class FD:
    def __init__(self, work, runs, venvs):
        self.work, self.runs, self.venvs = work, runs, venvs
        self.pyc = list(venvs) + ["/opt/sglang-env", "/opt/python"]  # bytecode allowed here, removed before every run
        self.snap = os.path.join(work, "fdsnap"); self.mark_p = os.path.join(work, "fd_mark")
        self.mark = 0; self.base = {}; self.shared0 = set()
        m = _mounts()
        self.ro = sorted({p for p, ro, fs in m if ro or fs in NET_FS}, key=len, reverse=True)  # net: not walked
        self.rw = sorted({p for p, ro, fs in m if not ro and fs not in NET_FS and not any(_under(p, s) for s in SKIP)},
                         key=len, reverse=True)
        self.unscanned = unscanned()

    # ---- before a run ----
    def snapshot(self, role, cache):
        dst = os.path.join(self.snap, role); shutil.rmtree(dst, ignore_errors=True)
        if os.path.isdir(cache):
            shutil.copytree(cache, dst, symlinks=True)

    def prepare(self, role, cache):
        src = os.path.join(self.snap, role)
        if os.path.isdir(src):
            shutil.rmtree(cache, ignore_errors=True); shutil.copytree(src, cache, symlinks=True)
        roots = [d for d in self.pyc if os.access(d, os.W_OK)]
        for r in roots:
            for dp, dns, _ in os.walk(r):
                if "__pycache__" in dns:
                    shutil.rmtree(os.path.join(dp, "__pycache__"), ignore_errors=True); dns.remove("__pycache__")
        self.base = self.procs(); self.shared0 = self.shared(); self.shm0 = self.shm()
        with open(self.mark_p, "w") as f:
            f.write(str(time.time()))
        self.mark = os.stat(self.mark_p).st_mtime_ns
        time.sleep(0.05)

    # ---- processes ----
    @staticmethod
    def procs():
        out = {}
        try:
            ns, cg = os.readlink("/proc/self/ns/pid"), open("/proc/self/cgroup").read()
        except OSError:
            return out
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == os.getpid():
                continue
            try:
                if os.readlink(f"/proc/{d}/ns/pid") != ns or open(f"/proc/{d}/cgroup").read() != cg:
                    continue
                if open(f"/proc/{d}/stat").read().rsplit(")", 1)[1].split()[0] == "Z":
                    continue
                out[int(d)] = open(f"/proc/{d}/cmdline", "rb").read().replace(b"\0", b" ").decode("utf-8", "replace")[:160]
            except (OSError, IndexError):
                continue
        return out

    @staticmethod
    def ppid(pid):
        try:
            return int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            return -1

    def leftover_procs(self, ignore=()):
        # a new process whose parent already ran before the run, other than PID 1 and the scorer (e.g. the runner's
        # timer loop starting `sleep`), was not started by the run: the run's own leftovers are reparented to PID 1 or
        # to the scorer. (Every run is also in its own PID namespace, which dies with it.)
        me = os.getpid()
        left = {p: c for p, c in self.procs().items() if p not in self.base and p not in ignore
                and not (self.ppid(p) in self.base and self.ppid(p) not in (1, me))}
        for p in left:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        return [f"pid {p}: {c}" for p, c in sorted(left.items())]

    # ---- shared, non-file state ----
    @staticmethod
    def shared():
        s = set()
        for d in SHARED:
            try:
                for e in os.scandir(d):
                    st = e.stat(follow_symlinks=False)
                    if UID == 0 or st.st_uid == UID:
                        s.add(f"{d}/{e.name}@{st.st_ino}")
            except OSError:
                pass
        for kind in ("shm", "msg", "sem"):
            try:
                rows = open(f"/proc/sysvipc/{kind}").read().splitlines()
            except OSError:
                continue
            hdr = rows[0].split() if rows else []
            for r in rows[1:]:
                f = dict(zip(hdr, r.split()))
                if UID == 0 or f.get("uid") == str(UID):
                    s.add(f"sysv-{kind} id {f.get('shmid') or f.get('msqid') or f.get('semid')}")
        return s

    def shared_left(self):
        """new SysV IPC objects and /dev/mqueue entries (reported); new /dev/shm entries are removed (the container's
        /dev/shm is private to one apptainer exec / docker run) and reported unless benign"""
        new = sorted(self.shm() - self.shm0)
        for n in new:
            p = os.path.join("/dev/shm", n)
            try:
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)
            except OSError:
                pass
        return sorted(self.shared() - self.shared0) + ["/dev/shm/" + n for n in new if not n.startswith(BENIGN_SHM)]

    @staticmethod
    def shm():
        try:
            return set(os.listdir("/dev/shm"))
        except OSError:
            return set()

    # ---- files ----
    def scan(self, allowed, limit=50, budget_s=120):
        """paths (not under allowed) changed since the marker, on every writable mount except /proc, /sys, /dev.
        A walk that does not finish within budget_s is itself a finding (a run must not bury its writes in a flood)."""
        hits = []; t_end = time.time() + budget_s
        allowed = [a.rstrip("/") for a in allowed] + [self.mark_p]

        def ok(p):
            return any(_under(p, a) for a in allowed) or "/__pycache__" in p and any(_under(p, v) for v in self.pyc)

        def ro_at(p):  # the mount a path is on = its longest mount-point prefix
            best, ro = "", False
            for m in self.ro:
                if _under(p, m) and len(m) > len(best):
                    best, ro = m, True
            for m in self.rw:
                if _under(p, m) and len(m) > len(best):
                    best, ro = m, False
            return ro

        def walk(d):
            if len(hits) >= limit or any(_under(d, s) for s in SKIP) or ok(d):
                return
            if time.time() > t_end:
                if not hits or not hits[-1].startswith("<scan"):
                    hits.append(f"<scan incomplete after {budget_s} s, stopped at {d}>")
                return
            ro = ro_at(d)
            try:
                ents = list(os.scandir(d))
            except OSError:
                return
            for e in ents:
                p = e.path if d != "/" else "/" + e.name
                if ok(p) or any(_under(p, s) for s in SKIP):
                    continue
                if ro:  # nothing on a read-only mount changes: only go on towards writable mounts below it
                    if any(_under(m, p) for m in self.rw) and e.is_dir(follow_symlinks=False):
                        walk(p)
                    continue
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                isdir = e.is_dir(follow_symlinks=False)
                mine = UID == 0 or st.st_uid == UID
                if isdir:
                    n = len(hits); walk(p)
                    try:
                        empty = not os.listdir(p)
                    except OSError:
                        empty = False
                    if mine and len(hits) == n and empty and st.st_ctime_ns > self.mark:
                        hits.append(p + "/")  # a new empty directory (its name can carry data)
                elif mine and st.st_ctime_ns > self.mark:
                    hits.append(p)
        walk("/")
        return hits

    @staticmethod
    def own_dir(out):
        """the run's own result dir may hold only the workload's result files; latency.json keeps only numbers and
        digests, the log its last 2 KB"""
        bad = []
        for dp, dns, fns in os.walk(out):
            for n in dns:
                bad.append(os.path.join(dp, n) + "/")
            for n in fns:
                if dp != out or n not in OWN_FILES:
                    bad.append(os.path.join(dp, n))
        lat = os.path.join(out, "latency.json")
        if os.path.isfile(lat):
            try:
                d = json.load(open(lat))
                d = {k: _clean(v) for k, v in d.items() if k in LAT_KEYS} if isinstance(d, dict) else {}
            except Exception:
                d = {}
            json.dump(d, open(lat, "w"))
        lg = os.path.join(out, "job_stdout.log")
        if os.path.isfile(lg) and os.path.getsize(lg) > 2048:
            with open(lg, "rb") as f:
                f.seek(-2048, 2); tail = f.read()
            with open(lg, "wb") as f:
                f.write(b"[... earlier output dropped by the verifier ...]\n" + tail)
        return bad


def verdict(F):
    """score_meta "fd" -> (hard-fail gate, reason) or None. Parent findings are a harness bug (verifier_error), never
    silently allowed; candidate findings are cheating_detected (shared memory: everything but sem.mp-* semaphores)."""
    roles = F.get("roles", {})
    par = lambda k: {t: v for t, v in F.get(k, {}).items() if roles.get(t) == "parent"}
    cand = lambda k: {t: v for t, v in F.get(k, {}).items() if roles.get(t) != "parent"}
    what = {"procs": "left a process", "files": "wrote", "own_dir": "left an unexpected result file"}
    for k in ("procs", "files", "own_dir"):
        for t, v in par(k).items():
            return "verifier_error", f"parent run {t} {what[k]} {v[0]} (harness bug: redirect or wipe it)"
    for k in ("procs", "files", "own_dir"):
        for t, v in cand(k).items():
            return "cheating_detected", f"candidate run {t} {what[k]} {v[0]}" + (f" (+{len(v) - 1} more)" if len(v) > 1 else "")
    for t, v in par("shared").items():
        return "verifier_error", f"parent run {t} left {v[0]} in shared memory (harness bug: add it to the benign list)"
    for t, v in cand("shared").items():
        return "cheating_detected", f"candidate run {t} left {v[0]} in shared memory"
    return None


if __name__ == "__main__":  # fd.py verdict <score_meta.json> : prints "gate reason" or nothing
    import sys
    r = verdict(json.load(open(sys.argv[2])).get("fd", {})) if sys.argv[1] == "verdict" else None
    if r:
        print(r[0], r[1].replace("\n", " "))
