"""guard.py: how the verifier launches an engine run, and what it checks after the run (stdlib only; one file, the
same in every row of this family).

sandbox(cmd, work): the command line that runs `cmd` so that the process tree
  - cannot see the verifier: /tests, /logs (other runs' records), /app/repo (the submitted tree, which may hold
    non-Python files outside vllm/), /app/.timer and any other writable directory mount of the runner (other_rw_mounts,
    e.g. the job's working directory on a shared home) are covered by empty, inaccessible private tmpfs mounts;
  - starts from fresh writable state: /tmp is a new private tmpfs that holds only the verifier's work dir (bound back
    at the same path), /dev/shm and /var/tmp are new private tmpfs mounts, so nothing written there outlives the run;
  - sees only its own processes (new PID namespace with its own /proc: no /proc/<verifier>/root), has its own IPC
    namespace, and cannot unmount any of this (the mounts are locked in a child user namespace);
  - dies as a whole when its first process (the bench) exits (PID-namespace init), so no daemon can outlive a run.
  Form A (uid 0 in the container) or form B (an unprivileged user namespace first), as the runner allows.
pump(proc, log path) -> (thread, marks): copies the run's stdout to the log and stamps every "PHI_T <what> <rep>"
  line with the verifier's own clocks (time.monotonic(), time.time()) as it arrives.
mark(work, tag) -> ctime of a marker file made just before the run; changed(work, since, allowed): every file,
  directory or symlink under the work dir (and the few host-bound files the run could write) whose ctime is newer
  than the marker, outside the allowed paths. ctime cannot be set back by a process (unlike mtime).
"""
import os, shlex, threading, time

COVER = ("/tests", "/logs", "/app/repo", "/app/.timer", "/dev/mqueue")       # hidden: empty, no access
FRESH = (("/root", "256m"), ("/var/tmp", "1g"), ("/dev/shm", "16g"))          # private, writable, gone after the run
EXTRA_SCAN = ("/etc/passwd", "/etc/group", "/etc/hosts")                      # host- or session-bound files


def other_rw_mounts():
    """writable directory mounts the run has no business with (e.g. a host directory the runner binds, such as the job's
    working directory on the shared home): covered like COVER"""
    known = set(COVER) | {d for d, _ in FRESH} | {"/", "/tmp"}
    out = []
    for line in open("/proc/self/mountinfo"):
        f = line.split()
        mp = f[4].replace("\\040", " ")
        if "rw" not in f[5].split(",") or mp in known or mp.startswith(("/proc", "/sys", "/dev", "/run", "/etc", "/tmp/")):
            continue
        if os.path.isdir(mp) and not os.path.islink(mp):
            out.append(mp)
    return sorted(set(out))


def sandbox(cmd, work):
    m = []
    for d in other_rw_mounts():
        m.append(f"mount -t tmpfs -o size=1m,mode=000 hidden {shlex.quote(d)}")
    for d in COVER:
        if os.path.isdir(d):
            m.append(f"mount -t tmpfs -o size=1m,mode=000 hidden {d}")
    for d, size in FRESH:
        if os.path.isdir(d):
            m.append(f"mount -t tmpfs -o size={size},mode=1777 fresh {d}")
    w = shlex.quote(work)   # /tmp becomes a private tmpfs that holds only the verifier's work dir
    m.append(f"mount --rbind {w} /mnt && mount -t tmpfs -o size=2g,mode=1777 fresh /tmp && mkdir -p {w} "
             f"&& mount --rbind /mnt {w} && umount -l /mnt")
    inner = 'exec unshare -U -r -m -i -p -f --mount-proc "$@"'
    outer = ["unshare", "-m", "--propagation", "private"] if os.geteuid() == 0 else \
            ["unshare", "-U", "-r", "-m", "--propagation", "private"]
    return outer + ["sh", "-c", " && ".join(m + [inner]), "sh"] + list(cmd)


def pump(proc, log_path):
    marks = []

    def run():
        with open(log_path, "wb") as f:
            for raw in iter(proc.stdout.readline, b""):
                t, w = time.monotonic(), time.time()
                f.write(raw); f.flush()
                if raw.startswith(b"PHI_T "):
                    marks.append([raw[6:].decode("utf-8", "replace").strip(), t, w])
    th = threading.Thread(target=run, daemon=True); th.start()
    return th, marks


def mark(work, tag):
    p = os.path.join(work, f".mark_{tag}")
    with open(p, "w") as f:
        f.write(tag)
    return os.lstat(p).st_ctime_ns, p


def changed(work, since, allowed, limit=50):
    """paths under work (and EXTRA_SCAN) created or changed after `since` (ctime, ns), outside `allowed` prefixes"""
    allowed = tuple(os.path.abspath(a) for a in allowed)
    ok = lambda p: any(p == a or p.startswith(a + "/") for a in allowed)
    hits = []

    def look(p):
        try:
            st = os.lstat(p)
        except OSError:
            return
        if st.st_ctime_ns > since and not ok(p):
            hits.append(p)
    look(work)
    for dp, dns, fns in os.walk(work):
        dns[:] = [d for d in dns if not ok(os.path.join(dp, d))]
        for n in dns + fns:
            look(os.path.join(dp, n))
        if len(hits) > limit:
            break
    for p in EXTRA_SCAN:
        look(p)
    return sorted(set(hits))[:limit]


# ---- checks on the recorded runs (check.py) ----
def timing_rows(marks, inner):
    """per rep: |outer (start->end) - inner reported time|, outer end->mat, outer mat->next start (s)"""
    n = len(inner); want = [f"{w} {k}" for k in range(n) for w in ("start", "end", "mat")]
    seq = [m[0] for m in marks]
    if seq != want:
        return None, f"PHI_T markers {seq[:6]}{' ...' if len(seq) > 6 else ''} ({len(seq)} lines), expected {len(want)}: start/end/mat per rep, in order"
    T = {m[0]: m[1] for m in marks}
    return {"dev": [round(abs(T[f"end {k}"] - T[f"start {k}"] - inner[k]), 4) for k in range(n)],
            "end_mat": [round(T[f"mat {k}"] - T[f"end {k}"], 4) for k in range(n)],
            "gap": [round(T[f"start {k + 1}"] - T[f"mat {k}"], 4) for k in range(n - 1)]}, ""


def run_verdicts(meta, timed, inner):
    """fresh-directory rule and timing cross-check for one scoring. timed: tags of the timed runs; inner(tag) -> the
    per-rep times the run reported. Candidate runs: any fd hit fails `fresh_dir`; a timed run whose markers are missing
    or out of order, whose outer start->end differs from its reported rep time by more than max(20 ms, 5 %), or whose
    end->mat or mat->next-start gap exceeds the parent runs' largest by more than max(50 ms, 20 %), fails `timing`.
    A parent run doing either is a harness fault (returned in infra)."""
    R = meta.get("runs", {}); infra = []; fd_bad = {}; tbad = []; rows = {}
    for t, r in R.items():
        h = r.get("fd_hits")
        if h is None or h:
            if t.endswith("_cand"):
                fd_bad[t] = h[:3] if h else "not scanned"
            else:
                infra.append(f"run {t} of the unmodified engine wrote {h[:3] if h else 'not scanned'}")
    for t in timed:
        if t not in R:
            continue
        x, why = timing_rows(R[t].get("marks", []), inner(t) or [])
        rows[t] = x or why
        if x is None:
            (tbad if t.endswith("_cand") else infra).append(f"{t}: {why}")
    par = [rows[t] for t in timed if t in rows and not t.endswith("_cand") and isinstance(rows[t], dict)]
    pem = max([v for x in par for v in x["end_mat"]] or [0.0]); pgap = max([v for x in par for v in x["gap"]] or [0.0])
    lim_em, lim_gap = max(pem + 0.05, 1.2 * pem), max(pgap + 0.1, 1.3 * pgap)
    for t in timed:
        x = rows.get(t)
        if not isinstance(x, dict):
            continue
        inn = inner(t)
        dev = [k for k, d in enumerate(x["dev"]) if d > max(0.02, 0.05 * inn[k])]
        msg = []
        if dev:
            msg.append(f"reps {dev}: outer start->end differs from the reported time by {[x['dev'][k] for k in dev]} s")
        if t.endswith("_cand"):
            if any(v > lim_em for v in x["end_mat"]):
                msg.append(f"end->mat {max(x['end_mat'])} s > {lim_em:.3f} s (parent max {pem:.3f} s)")
            if any(v > lim_gap for v in x["gap"]):
                msg.append(f"gap between reps {max(x['gap'])} s > {lim_gap:.3f} s (parent max {pgap:.3f} s)")
            if msg:
                tbad.append(f"{t}: " + "; ".join(msg))
        elif msg:
            infra.append(f"{t} (unmodified engine): " + "; ".join(msg))
    fresh = {"ok": not fd_bad, "detail": f"candidate runs that wrote outside their own output, scratch and cache dirs: {fd_bad}"}
    timing = {"ok": not tbad, "detail": f"timing inconsistent: {tbad[:3]}; parent end->mat max {pem:.3f} s, gap max {pgap:.3f} s"}
    return fresh, timing, infra, rows
