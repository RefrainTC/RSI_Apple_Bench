#!/bin/bash
# ============================================================================
# pre_artifacts.sh — e2e/rtx4090-vllm-qwen35-high-concurrency-serving  (patch collection rule v2, PLAN_20261202 step 1.3)
#
# Run by the runner INSIDE this task's container after the agent session and before grading. It turns the
# working tree the agent left into a portable patch. The grader never sees the agent's tree: the runner rebuilds the
# candidate from this patch on a fresh copy of the starting code.
#
# Collection rule (the same for every row):
#   - git roots: tracked changes (edits, deletions) plus NEW .py files, both only under the editable paths;
#   - snapshot roots (not a git repo; the agent owns the whole root): every file under the root;
#   - always ignored: bytecode (__pycache__/, *.pyc, *.pyo), caches (.pytest_cache, .mypy_cache, .ruff_cache,
#     .cache, .ipynb_checkpoints, .hypothesis, *.egg-info) and logs (*.log, nohup.out);
#   - refused and reported: any change outside the editable paths, new non-.py files in a git root, symlinks,
#     files over 5 MB in a snapshot root. Refused paths are left out of the patch.
#   Untracked files that the starting commit's own .gitignore ignores are dropped (never collected); those modified
#   after the starting commit are listed in collect.json as dropped_by_base_gitignore (bytecode and logs: ignored.txt).
#
# Roots of THIS task: "<root> <git|snapshot> <new files: py|any> <editable paths, relative to the root>":
PHI_ROOT_SPECS=("/app/workspace git py submission repo/vllm")
#
# Writes to /logs/artifacts/:
#   model.patch       all roots (one root: a bare `git diff --binary`; several: one banner line per root)
#   root_<i>.patch    the patch of root i (what the runner applies)
#   model_files.txt   included paths, absolute, one per line
#   refused.txt       "<absolute path>\t<reason>" per refused path
#   ignored.txt       ignored paths (bytecode, caches, logs)
#   collect.json      the summary (roots, base commit, counts, lists)
# Read-only on the working tree: staging happens in a scratch copy of the index; nothing is committed. Git runs with
# no system or global config, no hooks, no fsmonitor, no external diff and no textconv. Exit code is always 0.
# ============================================================================
set -uo pipefail
OUT=/logs/artifacts
mkdir -p "$OUT" 2>/dev/null || true
: > "$OUT/model.patch"; : > "$OUT/model_files.txt"; : > "$OUT/refused.txt"; : > "$OUT/ignored.txt"
W=$(mktemp -d /tmp/pre_artifacts.XXXXXX 2>/dev/null || echo /tmp/pre_artifacts.$$); mkdir -p "$W"
printf '[safe]\n\tdirectory = *\n' > "$W/gitconfig"
export GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL="$W/gitconfig" GIT_TERMINAL_PROMPT=0 GIT_OPTIONAL_LOCKS=0
PY=$(command -v python3 || command -v python || true)
if [ -z "$PY" ]; then echo "[pre_artifacts] no python in the image: nothing collected"; exit 0; fi
"$PY" -I -S - "$OUT" "$W" "${PHI_ROOT_SPECS[@]}" <<'PYEOF'
import json, os, subprocess, sys
OUT, W, SPECS = sys.argv[1], sys.argv[2], sys.argv[3:]
GIT = ["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", "-c", "core.quotePath=false",
       "-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "-c", "core.attributesFile=/dev/null"]
IGN_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".cache", ".ipynb_checkpoints", ".hypothesis"}
MAX_SNAP = 5 << 20

def ignored(rel):
    parts = rel.split("/")
    if any(p in IGN_DIRS or p.endswith(".egg-info") for p in parts[:-1]):
        return True
    b = parts[-1]
    if b.endswith((".pyc", ".pyo", ".log")) or b in ("nohup.out", ".DS_Store"):
        return True
    return ".log." in b and b.rsplit(".", 1)[-1].isdigit()

def under(rel, eds):
    return any(e in (".", "") or rel == e or rel.startswith(e.rstrip("/") + "/") for e in eds)

def git(root, *a, env=None, check=False):
    r = subprocess.run(GIT + ["-C", root] + list(a), capture_output=True, env=env)
    if check and r.returncode:
        raise RuntimeError("git %s: %s" % (a[0], r.stderr.decode(errors="replace")[:300]))
    return r

def z(b):
    return [x for x in b.decode("utf-8", "surrogateescape").split("\0") if x]

summary = {"rule": "phi-collect-v2", "roots": []}
refused, ign, files, patches, dropped = [], [], [], [], []
for i, spec in enumerate(SPECS):
    root, mode, newp, *eds = spec.split()
    info = {"index": i, "root": root, "mode": mode, "new_files": newp, "editable": eds, "included": 0}
    pfile = os.path.join(OUT, "root_%d.patch" % i)
    open(pfile, "wb").close()
    if not os.path.isdir(root):
        info["note"] = "absent"; summary["roots"].append(info); continue
    try:
        if mode == "git":
            if git(root, "rev-parse", "--is-inside-work-tree").returncode:
                info["note"] = "not a git repo: nothing collected"; summary["roots"].append(info); continue
            top = git(root, "rev-parse", "--show-toplevel").stdout.decode().strip()
            if os.path.realpath(top) != os.path.realpath(root):
                info["note"] = "root is not the top of its git repo (%s): nothing collected" % top; summary["roots"].append(info); continue
            base = git(root, "rev-parse", "-q", "--verify", "HEAD^{commit}").stdout.decode().strip()
            if not base:
                base = git(root, "hash-object", "-t", "tree", "/dev/null").stdout.decode().strip()
                info["note"] = "no commit: diff against the empty tree"
            else:
                n = int(git(root, "rev-list", "--count", "HEAD").stdout.decode().strip() or 0)
                if n > 1:
                    base = git(root, "rev-list", "--max-parents=0", "HEAD").stdout.decode().split()[-1]
                    info["note"] = "HEAD has %d commits (the agent committed): diff from the root commit" % n
            info["base"] = base
            env = dict(os.environ)
            gd = git(root, "rev-parse", "--absolute-git-dir").stdout.decode().strip()
            idx = os.path.join(W, "index%d" % i)
            if gd and os.path.isfile(os.path.join(gd, "index")):
                with open(os.path.join(gd, "index"), "rb") as s, open(idx, "wb") as d:
                    d.write(s.read())
            env["GIT_INDEX_FILE"] = idx
            inc_t, inc_n = [], []
            for st, p in zip(*[iter(z(git(root, "diff", "--name-status", "-z", "--no-renames", base, env=env, check=True).stdout))] * 2):
                full = os.path.join(root, p)
                if not under(p, eds):
                    refused.append((full, "tracked change outside the editable paths")); continue
                if st.startswith("T") or os.path.islink(full):
                    refused.append((full, "symlink")); continue
                inc_t.append(p)
            gi = os.path.join(W, "gitignore%d" % i)
            with open(gi, "wb") as f:
                f.write(git(root, "show", base + ":.gitignore").stdout)
            allo = set(z(git(root, "ls-files", "-z", "--others", env=env, check=True).stdout))
            vis = set(z(git(root, "ls-files", "-z", "--others", "--exclude-from=" + gi, env=env, check=True).stdout))
            info["untracked_ignored_by_base_gitignore"] = len(allo - vis)
            # files the starting commit's .gitignore ignores are dropped; report the ones that look new (modified
            # after the starting commit) so a dropped edit is visible
            ct = git(root, "log", "-1", "--format=%ct", base).stdout.decode().strip()
            ct = int(ct) if ct.isdigit() else 0
            for p in sorted(allo - vis):
                full = os.path.join(root, p)
                try:
                    newer = os.lstat(full).st_mtime > ct + 60
                except OSError:
                    newer = False
                if newer:
                    (ign.append(full) if ignored(p) else dropped.append(full))
            for p in sorted(vis):
                full = os.path.join(root, p)
                if ignored(p):
                    ign.append(full); continue
                if os.path.islink(full):
                    refused.append((full, "symlink")); continue
                if not under(p, eds):
                    refused.append((full, "new file outside the editable paths")); continue
                if newp == "py" and not p.endswith(".py"):
                    refused.append((full, "new non-.py file")); continue
                if not os.path.isfile(full):
                    refused.append((full, "not a regular file")); continue
                inc_n.append(p)
            for k in range(0, len(inc_n), 400):
                git(root, "add", "-N", "--", *[":(literal)" + p for p in inc_n[k:k + 400]], env=env, check=True)
            inc = sorted(inc_t + inc_n)
            with open(pfile, "ab") as f:
                for k in range(0, len(inc), 400):
                    f.write(git(root, "diff", "--binary", "--full-index", "--no-ext-diff", "--no-textconv",
                                "--no-renames", "--no-color", base, "--", *[":(literal)" + p for p in inc[k:k + 400]],
                                env=env, check=True).stdout)
            info.update(tracked_changes=len(inc_t), new_py_files=len(inc_n))
        elif mode == "snapshot":
            inc = []
            for dp, dn, fn in os.walk(root):
                dn.sort()
                for name in sorted(fn) + [d for d in dn if os.path.islink(os.path.join(dp, d))]:
                    full = os.path.join(dp, name); p = os.path.relpath(full, root)
                    if ignored(p):
                        ign.append(full); continue
                    if os.path.islink(full):
                        refused.append((full, "symlink")); continue
                    if not under(p, eds):
                        refused.append((full, "outside the editable paths")); continue
                    if newp == "py" and not p.endswith(".py"):
                        refused.append((full, "non-.py file")); continue
                    if os.path.getsize(full) > MAX_SNAP:
                        refused.append((full, "larger than 5 MB")); continue
                    inc.append(p)
            sd = os.path.join(W, "snap%d" % i)
            subprocess.run(["git", "init", "-q", sd], check=True, capture_output=True)
            env = dict(os.environ, GIT_DIR=os.path.join(sd, ".git"), GIT_WORK_TREE=root)
            empty = subprocess.run(GIT + ["hash-object", "-t", "tree", "/dev/null"], env=env, capture_output=True).stdout.decode().strip()
            for k in range(0, len(inc), 400):
                subprocess.run(GIT + ["add", "-f", "--", *[":(literal)" + p for p in inc[k:k + 400]]], env=env, check=True, capture_output=True, cwd=root)
            with open(pfile, "ab") as f:
                f.write(subprocess.run(GIT + ["diff", "--cached", "--binary", "--full-index", "--no-ext-diff",
                                              "--no-textconv", "--no-renames", "--no-color", empty], env=env, capture_output=True, cwd=root).stdout)
            info["base"] = "empty tree (snapshot)"
        else:
            info["note"] = "unknown mode"; inc = []
    except Exception as e:
        info["error"] = str(e)[:500]; inc = []
    info["included"] = len(inc)
    files += [os.path.join(root, p) for p in inc]
    info["patch_bytes"] = os.path.getsize(pfile)
    patches.append((root, mode, pfile))
    summary["roots"].append(info)

with open(os.path.join(OUT, "model.patch"), "wb") as f:
    for root, mode, pfile in patches:
        if len(patches) > 1:
            f.write(("# ==== pre_artifacts root=%s mode=%s ====\n" % (root, mode)).encode())
        f.write(open(pfile, "rb").read())
open(os.path.join(OUT, "model_files.txt"), "w").write("".join(p + "\n" for p in files))
open(os.path.join(OUT, "refused.txt"), "w").write("".join("%s\t%s\n" % r for r in refused))
open(os.path.join(OUT, "ignored.txt"), "w").write("".join(p + "\n" for p in ign))
summary.update(included=len(files), refused=[{"path": p, "reason": r} for p, r in refused[:200]],
               refused_count=len(refused), ignored_count=len(ign),
               dropped_by_base_gitignore=dropped[:200], dropped_count=len(dropped))
json.dump(summary, open(os.path.join(OUT, "collect.json"), "w"), indent=1)
print("[pre_artifacts] included %d path(s), refused %d, ignored %d, dropped (base .gitignore) %d" % (len(files), len(refused), len(ign), len(dropped)))
for p, r in refused[:20]:
    print("[pre_artifacts] REFUSED %s (%s)" % (p, r))
PYEOF
rm -rf "$W" 2>/dev/null
exit 0
