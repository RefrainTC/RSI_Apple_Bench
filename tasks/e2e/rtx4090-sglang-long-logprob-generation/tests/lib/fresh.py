"""fresh.py : the fresh-directory rule of lib/score.py (stdlib only). No data written by candidate code during one run
can be read by a later run of the same scoring:
  before every run   the role's compile caches are reset to the snapshot taken right after that role's warm-up (the
                     warm-ups run on other prompt seeds than the scored reps, loads.json "wu"), and every __pycache__
                     under the work dir, the venvs and /opt is removed; HOME, TMPDIR and the output dir are fresh, and
                     the sandbox (score.py) gives the run a private, empty /dev/shm and /var/tmp
  after every run    (process tree dead) every file, symlink or socket created or changed during the run (ctime at or
                     after a marker made just before it; a writer cannot set ctime back) on any writable mount is
                     listed, except the allowed set: the run's own output and scratch dirs, the role's cache dir (reset
                     before the next run), __pycache__ dirs (removed before the next run), the timer daemon's files,
                     score.py's own meta file, and paths the sandbox masks (out of the run's reach). Anything else is a
                     hit: in a candidate run a hard fail (cheating_detected), in a parent run a harness bug.
Directories themselves are not listed (creating a file changes its parent's ctime); data hidden only in the names of
new empty directories would not be seen."""
import os, shutil, stat, time

TIMER_FILES = {"start_epoch", "budget_secs", "remaining_secs", "elapsed_secs", "timer.pid", ".timer.lock"}
PSEUDO_FS = {"proc", "sysfs", "devtmpfs", "devpts", "cgroup", "cgroup2", "mqueue", "debugfs", "tracefs", "securityfs",
             "pstore", "bpf", "fusectl", "configfs", "hugetlbfs", "autofs", "binfmt_misc", "efivarfs", "nsfs"}
SHM = "/dev/shm"


def writable_roots():
    """mount points that may be written (rw option, not a pseudo file system), outermost first; / if it is rw"""
    roots = []
    try:
        for ln in open("/proc/self/mounts"):
            f = ln.split()
            if len(f) < 4 or f[2] in PSEUDO_FS:
                continue
            mp = f[1].replace("\\040", " ")
            if "rw" not in f[3].split(","):
                continue
            if mp in ("/proc", "/sys", "/dev") or mp.startswith(("/proc/", "/sys/")) or \
                    (mp.startswith("/dev/") and not mp.startswith(SHM)) or mp.startswith(SHM):
                continue
            roots.append(mp)
    except OSError:
        roots = ["/"]
    roots = sorted(set(roots), key=len)
    out = []
    for r in roots:   # drop roots inside an already listed one (os.walk descends into nested mounts by itself)
        if not any(r == o or r.startswith(o.rstrip("/") + "/") for o in out):
            out.append(r)
    return out or ["/"]


def wipe_pycache(dirs):
    for d in dirs:
        for dp, dns, _ in os.walk(d):
            for n in list(dns):
                if n == "__pycache__":
                    shutil.rmtree(os.path.join(dp, n), ignore_errors=True); dns.remove(n)


def reset_cache(cache, snap):
    shutil.rmtree(cache, ignore_errors=True)
    if os.path.isdir(snap):
        shutil.copytree(snap, cache, symlinks=True)
    else:
        os.makedirs(cache, exist_ok=True)


def snapshot(cache, snap):
    shutil.rmtree(snap, ignore_errors=True)
    if os.path.isdir(cache):
        shutil.copytree(cache, snap, symlinks=True)
    else:
        os.makedirs(snap, exist_ok=True)


def marker(path):
    with open(path, "w") as f:
        f.write(str(time.time()))
    return os.lstat(path).st_ctime_ns


def scan(since, allowed_dirs, allowed_files, skip=()):
    """files (not directories) on writable mounts with ctime >= since, outside the allowed set; paths under skip
    (masked inside the sandbox) are not walked"""
    ad = [a.rstrip("/") for a in allowed_dirs] + [x.rstrip("/") for x in skip]
    af = set(allowed_files)
    hits = []

    def allowed(p):
        if p in af or "/__pycache__/" in p or p.endswith("/__pycache__"):
            return True
        if p.startswith("/app/.timer/") and (os.path.basename(p) in TIMER_FILES or os.path.basename(p).startswith("alert_")
                                             or "/.timer.lock" in p):
            return True
        return any(p == a or p.startswith(a + "/") for a in ad)

    def check(p):
        if allowed(p):
            return
        try:
            st = os.lstat(p)
        except OSError:
            return
        if st.st_ctime_ns >= since and not stat.S_ISDIR(st.st_mode):
            hits.append(p)

    for root in writable_roots():
        if not os.path.isdir(root) or os.path.islink(root):   # a bind-mounted file (e.g. /etc/hosts)
            check(root); continue
        for dp, dns, fns in os.walk(root):
            if dp == "/":
                dns[:] = [d for d in dns if d not in ("proc", "sys", "dev")]
            dns[:] = [d for d in dns if not allowed(os.path.join(dp, d))]
            for fn in fns:
                check(os.path.join(dp, fn))
    return sorted(set(hits))
