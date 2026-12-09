"""phi_guard.py : run isolation, the fresh-directory rule and the outer timing cross-check for this task's scorer
(stdlib only; imported by lib/score_*.py and lib/check_*.py; the same file in every package of this batch).

sandbox(cmd, hide)   -> argv: run cmd in new user, mount, PID and IPC namespaces (unshare; form A as container root,
    form B otherwise). Inside: /tests, /logs and the verifier's private dirs (`hide`, e.g. the calibrated references)
    are empty mode-000 tmpfs; every other writable directory mount except / and /tmp (/dev/shm, /var/tmp, /root, the
    graded tree, the timer dir, a bound host directory, ...) is a fresh empty tmpfs that is gone when the run ends. The
    mounts are locked (made in an outer namespace), the run sees only its own processes (no /proc/<verifier>/root),
    and all its processes die with it. What stays writable and persistent is /tmp (the run's venv, scratch, cache and
    output dirs live there) and single-file mounts: scan() covers those.
wipe_pycache(roots)  : delete every __pycache__ dir under roots (before every run; bytecode is never carried over).
marker(path)         -> ns: a marker file made just before the run starts.
scan(t_ns, allowed)  -> [paths]: files created or changed (mtime or ctime) after the marker in the writable places
    the sandbox keeps, except the allowed prefixes and __pycache__ dirs. Call it once the run's process group is dead.
Reader               : reads the bench's marker pipe (fd PHI_T_FD) and stamps every `PHI_T <start|end|mat> <rep>` line
    with this process's time.monotonic() (the bench writes them around each timed region).
timing(marks, inner, ...) : the outer cross-check of the bench's own per-rep times (see the function)."""
import os, re, shlex, threading, time

SKIP_TOP = ("/proc", "/sys")
KEEP = {"/", "/tmp", "/dev", "/dev/pts"}


def _unesc(s):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), s)


def mounts():
    """[(mountpoint, rw, fstype)] of this mount namespace."""
    out = []
    for ln in open("/proc/self/mountinfo"):
        a, b = ln.split(" - ", 1)
        f = a.split(); mp = _unesc(f[4]); opts = f[5].split(","); fs = b.split()[0]
        out.append((mp, "rw" in opts, fs))
    return out


def _writable(mp):
    try:
        return not (os.statvfs(mp).f_flag & os.ST_RDONLY)
    except OSError:
        return False


def fresh_mounts():
    """Writable directory mounts that the sandbox replaces by a fresh tmpfs."""
    res = []
    for mp, rw, fs in mounts():
        if not rw or mp in KEEP or mp.startswith(SKIP_TOP) or mp.startswith("/tmp/") or not os.path.isdir(mp):
            continue
        if mp in ("/tests", "/logs") or not _writable(mp):
            continue
        if mp not in res:
            res.append(mp)
    return res


def sandbox(cmd, hide=()):
    hide = ["/tests", "/logs"] + [h for h in hide if h not in ("/tests", "/logs")]
    for h in hide:
        os.makedirs(h, exist_ok=True) if h.startswith("/tmp/") else None
    hide = [h for h in hide if os.path.isdir(h)]
    m = ["mount -t tmpfs -o size=8g,mode=1777 phi_fresh %s" % shlex.quote(d) for d in fresh_mounts()]
    m += ["mount -t tmpfs -o size=1m,mode=000 phi_hidden %s" % shlex.quote(d) for d in hide]
    script = " && ".join(m) + ' && exec unshare -U -r -m -p -i -f --mount-proc "$@"'
    outer = ["unshare", "-m", "--propagation", "private"] if os.getuid() == 0 else \
            ["unshare", "-U", "-r", "-m", "--propagation", "private"]
    return outer + ["sh", "-c", script, "sh"] + list(cmd)


def wipe_pycache(roots):
    import shutil
    for r in roots:
        for dp, dns, _ in os.walk(r):
            for d in list(dns):
                if d == "__pycache__":
                    shutil.rmtree(os.path.join(dp, d), ignore_errors=True); dns.remove(d)


def marker(path):
    with open(path, "w") as f:
        f.write(str(time.time()))
    return os.stat(path).st_mtime_ns


def scan_roots():
    """Writable places that persist across runs: the /tmp mount and writable single-file mounts."""
    roots = ["/tmp"]
    for mp, rw, fs in mounts():
        if rw and os.path.isfile(mp) and _writable(mp) and mp not in roots:
            roots.append(mp)
    return roots


def scan(t_ns, allowed, limit=200):
    allowed = tuple(os.path.abspath(a).rstrip("/") for a in allowed)
    hits = []

    def ok(p):
        return any(p == a or p.startswith(a + "/") for a in allowed)

    def new(st):
        return st.st_mtime_ns > t_ns or st.st_ctime_ns > t_ns

    for root in scan_roots():
        if os.path.isfile(root):
            try:
                if new(os.lstat(root)) and not ok(root):
                    hits.append(root)
            except OSError:
                pass
            continue
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                it = list(os.scandir(d))
            except OSError:
                continue
            for e in it:
                p = e.path
                if ok(p):
                    continue
                try:
                    st = e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name != "__pycache__":
                        stack.append(p)
                elif new(st):
                    hits.append(p)
                    if len(hits) >= limit:
                        return hits
    return hits


class Reader(threading.Thread):
    """Reads the bench's marker pipe (fd PHI_T_FD in the run's environment, written with an os.write bound before the
    engine is imported) and stamps every `PHI_T <start|end|mat> <rep>` line with time.monotonic(); any other line
    is kept as ["bad", -1, t] (the timing check then fails)."""
    RX = re.compile(rb"^PHI_T (start|end|mat) (\d+)$")

    def __init__(self, fd):
        super().__init__(daemon=True)
        self.fd, self.marks = fd, []

    def run(self):
        buf = b""
        with os.fdopen(self.fd, "rb", buffering=0) as f:
            while True:
                chunk = f.read(4096)
                if not chunk:
                    break
                t = time.monotonic(); buf += chunk
                while b"\n" in buf:
                    ln, buf = buf.split(b"\n", 1)
                    m = self.RX.match(ln.strip())
                    self.marks.append([m.group(1).decode(), int(m.group(2)), t] if m else ["bad", -1, t])


def timing(marks, inner, reps, abs_s=0.02, rel=0.05):
    """marks: [[kind, rep, t]] of one run (in arrival order); inner: the bench's own time per rep (s).
    Every rep r in 0..reps-1 must show start r < end r < mat r, in this order and once each. Returns
    {"ok", "reason", "diff_s": [outer - inner], "gap_s": [mat - end]}: ok False if markers are missing, repeated or
    out of order, or if |outer - inner| > max(abs_s, rel * inner) for a rep. The mat gaps are compared across roles
    by gap_check()."""
    seq = [(k, r) for k, r, _ in marks]
    want = [(k, r) for r in range(reps) for k in ("start", "end", "mat")]
    if seq != want:
        return {"ok": False, "reason": f"markers {seq[:12]} != expected order for {reps} reps", "diff_s": [], "gap_s": []}
    if len(inner or []) != reps:
        return {"ok": False, "reason": f"bench reported {len(inner or [])} rep times, expected {reps}", "diff_s": [], "gap_s": []}
    T = {(k, r): t for k, r, t in marks}
    diff = [round((T[("end", r)] - T[("start", r)]) - inner[r], 4) for r in range(reps)]
    gap = [round(T[("mat", r)] - T[("end", r)], 4) for r in range(reps)]
    bad = [r for r in range(reps) if abs(diff[r]) > max(abs_s, rel * inner[r])]
    return {"ok": not bad, "reason": f"outer vs inner time differs beyond max({abs_s}s, {rel:.0%}) in reps {bad}" if bad else "",
            "diff_s": diff, "gap_s": gap}


def gap_check(cand_gaps, parent_gaps, abs_s=0.05, rel=0.20):
    """Outputs returned before the work was done: a candidate end->mat gap above the parent's largest by more than
    max(abs_s, rel x that gap)."""
    if not parent_gaps:
        return {"ok": False, "reason": "no parent end->mat gaps"}
    pm = max(parent_gaps); lim = pm + max(abs_s, rel * pm)
    bad = [round(g, 4) for g in cand_gaps if g > lim]
    return {"ok": not bad, "parent_max_gap_s": round(pm, 4), "limit_s": round(lim, 4),
            "reason": f"candidate end->mat gaps {bad} > {lim:.4f} s" if bad else ""}
