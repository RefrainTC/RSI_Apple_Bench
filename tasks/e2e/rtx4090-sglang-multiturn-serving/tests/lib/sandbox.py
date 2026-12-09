"""sandbox.py : isolation helpers for the scorer's runs (stdlib only, imported by score.py).

wrap(cmd, hide)        the command, started in new user + mount + PID namespaces in which every directory in `hide`
                       (the tests dir, /logs) is covered by an empty tmpfs. The mount is made in an outer namespace,
                       so the inner process cannot unmount it; with its own PID namespace and /proc it cannot reach the
                       verifier's processes or their /proc/<pid>/root. When the container user is root (a --fakeroot
                       runtime) the outer step needs no user namespace; otherwise it makes one (`unshare -U -r`).
                       Writable network mounts are hidden the same way, and /var/tmp (possibly the host's, persistent)
                       is replaced by an empty private tmpfs.
                       If PHI_SANDBOX names an executable (the runner library's wrapper), it is used instead:
                       PHI_SANDBOX <hide dirs...> -- <cmd...>.
marker(dir)            a fresh file whose ctime marks the start of a run; returns its ctime in ns.
stray_files(t, allow)  files created or changed (ctime > t) on every writable, local mount, outside the allowed
                       directories (an entry ending in * is a path prefix) and outside any __pycache__ directory. Network mounts are not walked (listed as
                       "unscanned:<mount>" once per call so the record shows them).
shm_list()             the entries of /dev/shm.
shm_remove(names)      removes those /dev/shm entries (call only with entries new since a run began).
wipe_pycache(roots)    removes every __pycache__ directory under the roots (symlinks not followed).
read_marks(fd, out)    reads "PHI_T <what> <rep> <inner clock>" lines from the bench's marker pipe and appends
                       [what, rep, verifier monotonic time, inner clock] to `out`."""
import os, shlex, shutil, time

SKIP_FS = {"proc", "sysfs", "cgroup", "cgroup2", "devtmpfs", "devpts", "mqueue", "hugetlbfs", "securityfs", "pstore",
           "efivarfs", "bpf", "debugfs", "tracefs", "fusectl", "configfs", "autofs", "binfmt_misc", "nsfs", "overlay_ro"}
NET_FS = {"nfs", "nfs4", "cifs", "smb3", "fuse.sshfs", "lustre", "gpfs", "beegfs", "ceph"}


def wrap(cmd, hide):
    hide = [os.path.realpath(h) for h in hide if os.path.isdir(h)]
    # writable network mounts the runtime added (e.g. a home bound as the job's working directory): hidden as well
    hide += [m for m in unscanned() if os.path.isdir(m) and m not in hide]
    ext = os.environ.get("PHI_SANDBOX", "")
    if ext and os.access(ext, os.X_OK):
        return [ext] + hide + ["--"] + list(cmd)
    mounts = [f"mount -t tmpfs -o size=1m,mode=000 phi_hidden {shlex.quote(h)}" for h in hide]
    if os.path.isdir("/var/tmp"):  # may be the host's persistent /var/tmp: each run gets its own, empty
        mounts.append("mount -t tmpfs -o size=256m,mode=1777 phi_vartmp /var/tmp")
    mounts = " && ".join(mounts) or "true"
    inner = mounts + ' && exec unshare -U -r -m -p -f --mount-proc "$@"'
    outer = ["unshare", "-m", "--propagation", "private"] if os.geteuid() == 0 else \
            ["unshare", "-U", "-r", "-m", "--propagation", "private"]
    return outer + ["sh", "-c", inner, "sh"] + list(cmd)


def marker(d):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, ".phi_marker_%d" % time.monotonic_ns())
    with open(p, "w") as f:
        f.write("x")
    t = os.lstat(p).st_ctime_ns
    os.unlink(p)
    time.sleep(0.02)  # ctime granularity: anything later is strictly newer
    return t


def _mounts():
    out = []
    for line in open("/proc/self/mounts"):
        f = line.split()
        if len(f) < 4:
            continue
        mp = f[1].replace("\\040", " "); fs = f[2]; opts = f[3].split(",")
        out.append((mp, fs, "ro" in opts))
    return out


def stray_files(t_ns, allow):
    allow = [os.path.realpath(a) for a in allow]
    ms = _mounts(); mps = {m for m, _, _ in ms}
    hits, done = [], set()

    def allowed(p):
        return "/__pycache__/" in p + "/" or any(p == a or p.startswith(a + "/") or (a.endswith("*") and p.startswith(a[:-1]))
                                                for a in allow)

    for mp, fs, ro in ms:
        if mp in done or ro or fs in SKIP_FS:
            continue
        if mp in ("/proc", "/sys", "/dev") or mp.startswith(("/proc/", "/sys/", "/dev/")):
            continue  # /dev/shm is handled by shm_list
        done.add(mp)
        if fs in NET_FS:
            hits.append("unscanned:" + mp) if not allowed(mp) else None
            continue
        if not os.path.isdir(mp):  # a single-file bind (/etc/hosts, ...)
            try:
                if os.lstat(mp).st_ctime_ns > t_ns and not allowed(mp):
                    hits.append(mp)
            except OSError:
                pass
            continue
        for dp, dns, fns in os.walk(mp):
            dns[:] = [d for d in dns if (os.path.join(dp, d) not in mps) and not allowed(os.path.join(dp, d))]
            for fn in fns:
                p = os.path.join(dp, fn)
                if allowed(p):
                    continue
                try:
                    if os.lstat(p).st_ctime_ns > t_ns:
                        hits.append(p)
                except OSError:
                    pass
    real = [h for h in hits if not h.startswith("unscanned:")]
    return real  # unscanned network mounts are reported separately by unscanned()


def unscanned():
    return sorted({m for m, fs, ro in _mounts() if fs in NET_FS and not ro})


def shm_list():
    try:
        return sorted(os.listdir("/dev/shm"))
    except OSError:
        return []


def shm_remove(names):
    """Removes the given /dev/shm entries (the container's private /dev/shm; only entries new since the run began)."""
    for n in names:
        p = os.path.join("/dev/shm", n)
        try:
            shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)
        except OSError:
            pass


def wipe_pycache(roots):
    for r in roots:
        if not os.path.isdir(r):
            continue
        for dp, dns, _ in os.walk(r):
            if "__pycache__" in dns:
                shutil.rmtree(os.path.join(dp, "__pycache__"), ignore_errors=True)
            dns[:] = [d for d in dns if d != "__pycache__"]


def read_marks(fd, out):
    with os.fdopen(fd, "rb", buffering=0) as f:
        buf = b""
        while True:
            chunk = f.read(4096)
            if not chunk:
                break
            now = time.monotonic()
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                parts = line.decode("utf-8", "replace").split()
                if len(parts) == 4 and parts[0] == "PHI_T":
                    try:
                        out.append([parts[1], int(parts[2]), round(now, 6), float(parts[3])])
                    except ValueError:
                        out.append(["bad", -1, round(now, 6), 0.0])
                else:
                    out.append(["bad", -1, round(now, 6), 0.0])
