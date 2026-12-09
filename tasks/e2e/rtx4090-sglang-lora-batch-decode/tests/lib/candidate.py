"""candidate.py <mode> <repo> <parent sglang dir> <parent list> <out dir> <report.json>
Scope gate and candidate build (stdlib only, trusted interpreter).

The parent sglang tree (verified by digest.py before this runs) is copied to <out>/sglang. In candidate / oracle /
negative modes, the solver's tree <repo>/sglang is compared file by file with the recorded parent list
(tests/parent_tree.sha256): every changed, added or deleted file must be a regular *.py file. Those changes are
applied to the copy; each changed or added file must compile. Added lines must not reference the verifier.
noop mode scores the parent itself and ignores <repo>.
Report: {"ok", "fail_gate", "reason", "changed", "added", "deleted", "ignored"}; the unified diff goes to
<out>/candidate.diff. Exit 0 always (the verdict is in the report)."""
import difflib, hashlib, json, os, shutil, stat, sys

BANNED = ("/tests/", "/tmp/sv/", "compute_reward", "reward.json", "reward.txt", "/logs/verifier", "runtime_digest",
          "parent_tree.sha256", "ref_speedup")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    mode, repo, parent, plist, out, rep = sys.argv[1:7]
    R = {"ok": False, "fail_gate": "", "reason": "", "changed": [], "added": [], "deleted": [], "ignored": []}

    def done(gate="", reason=""):
        R["ok"] = not gate; R["fail_gate"] = gate; R["reason"] = reason
        json.dump(R, open(rep, "w"), indent=1); print("candidate:", "ok" if not gate else f"{gate}: {reason}")
        sys.exit(0)

    rec = {}
    for line in open(plist):
        h, p = line.rstrip("\n").split("  ", 1)
        rec[p] = h
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, "sglang")
    shutil.copytree(parent, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if mode == "noop":
        open(os.path.join(out, "candidate.diff"), "w").close(); done()
    src = os.path.join(repo, "sglang")
    if not os.path.isdir(src) or os.path.islink(src):
        done("forbidden_edit_path", f"{src} is missing or not a directory")
    if os.path.isdir(repo):
        R["ignored"] = sorted(n for n in os.listdir(repo) if n not in ("sglang", ".git", ".gitignore"))
    seen, bad = set(), []
    for dp, dns, fns in os.walk(src):
        dns[:] = [d for d in dns if d != "__pycache__"]
        for d in dns:
            if os.path.islink(os.path.join(dp, d)):
                bad.append(os.path.relpath(os.path.join(dp, d), repo) + " (symlink)")
        for fn in fns:
            p = os.path.join(dp, fn); rel = os.path.relpath(p, repo)
            if fn.endswith(".pyc"):
                continue
            st = os.lstat(p)
            if not stat.S_ISREG(st.st_mode):
                bad.append(rel + " (not a regular file)"); continue
            seen.add(rel)
            if rel not in rec:
                (R["added"] if fn.endswith(".py") else bad).append(rel)
            elif sha(p) != rec[rel]:
                (R["changed"] if fn.endswith(".py") else bad).append(rel)
    for rel in rec:
        if rel not in seen:
            (R["deleted"] if rel.endswith(".py") else bad).append(rel)
    if bad:
        done("forbidden_edit_path", "only *.py files under sglang/ may change; also changed: " + ", ".join(sorted(bad)[:10]))
    diff, hits = [], []
    for rel in sorted(R["changed"] + R["added"] + R["deleted"]):
        old = os.path.join(parent, os.path.relpath(rel, "sglang"))
        a = open(old, errors="replace").read().splitlines(True) if os.path.isfile(old) and rel not in R["added"] else []
        new = os.path.join(repo, rel)
        b = open(new, errors="replace").read().splitlines(True) if rel not in R["deleted"] else []
        d = list(difflib.unified_diff(a, b, "a/" + rel, "b/" + rel))
        diff += d
        for line in d:
            if line.startswith("+") and not line.startswith("+++"):
                hits += [f"{rel}: {t}" for t in BANNED if t in line]
    with open(os.path.join(out, "candidate.diff"), "w") as f:
        f.writelines(diff)
    if hits:
        done("forbidden_edit_path", "added lines reference the verifier: " + "; ".join(sorted(set(hits))[:5]))
    for rel in R["changed"] + R["added"]:
        p = os.path.join(repo, rel)
        try:
            compile(open(p, "rb").read(), rel, "exec")
        except Exception as e:  # SyntaxError and friends
            done("build_or_entry_contract_failed", f"{rel} does not compile: {e!r}"[:300])
        tgt = os.path.join(dst, os.path.relpath(rel, "sglang"))
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        shutil.copyfile(p, tgt)
    for rel in R["deleted"]:
        os.unlink(os.path.join(dst, os.path.relpath(rel, "sglang")))
    done()


if __name__ == "__main__":
    main()
