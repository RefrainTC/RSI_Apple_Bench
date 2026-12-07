"""candidate.py <mode> <repo> <parent dir> <parent list> <out dir> <report.json>
Scope gate and candidate build (stdlib only, trusted interpreter).

<parent dir> is the unmodified engine tree (/opt/engine-src/python, checked by digest.py before this runs). It is
first copied to <out>/baseline_repo and that copy is checked entry by entry against <parent list>
(tests/parent_tree.list: 'f <sha256>  python/<path>' and 'l <target>  python/<path>'); any difference is a
verifier_error. The candidate <out>/repo is a second copy. In candidate / oracle / negative modes, the solver's tree
<repo> (/app/repo) is compared with the same list: every changed, added or deleted entry must be a regular *.py file
under sglang/ (the top-level .gitignore and .git are ignored). Those changes are applied to <out>/repo; each changed or
added file must compile, and added lines must not reference the verifier. noop mode scores the parent itself.
Report: {"ok", "fail_gate", "reason", "changed", "added", "deleted", "ignored"}; the unified diff goes to
<out>/candidate.diff. Exit 0 always (the verdict is in the report)."""
import difflib, hashlib, json, os, shutil, stat, sys

BANNED = ("/tests/", "compute_reward", "reward.json", "reward.txt", "/logs/verifier", "runtime_digest",
          "parent_tree.list", "ref_speedup", "verify_regression_real", "_bench_rounds", "_candidate_runner")


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def listing(root):
    """{relpath: ('f', sha) | ('l', target)} for every file and symlink under root (python/ prefix, as the list)."""
    out = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d != "__pycache__" and not (dp == root and d == ".git")]
        for n in list(dns):
            p = os.path.join(dp, n)
            if os.path.islink(p):
                out["python/" + os.path.relpath(p, root)] = ("l", os.readlink(p)); dns.remove(n)
        for fn in fns:
            p = os.path.join(dp, fn); rel = os.path.relpath(p, root)
            if fn.endswith(".pyc") or (dp == root and fn == ".gitignore"):
                continue
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out["python/" + rel] = ("l", os.readlink(p))
            elif stat.S_ISREG(st.st_mode):
                out["python/" + rel] = ("f", sha(p))
            else:
                out["python/" + rel] = ("o", "")
    return out


def main():
    mode, repo, parent, plist, out, rep = sys.argv[1:7]
    R = {"ok": False, "fail_gate": "", "reason": "", "changed": [], "added": [], "deleted": [], "ignored": []}

    def done(gate="", reason=""):
        R["ok"] = not gate; R["fail_gate"] = gate; R["reason"] = reason
        json.dump(R, open(rep, "w"), indent=1); print("candidate:", "ok" if not gate else f"{gate}: {reason}")
        sys.exit(0)

    rec = {}
    for line in open(plist):
        kind, rest = line.rstrip("\n").split(" ", 1)
        val, path = rest.split("  ", 1)
        rec[path] = (kind, val)
    os.makedirs(out, exist_ok=True)
    base, cand = os.path.join(out, "baseline_repo"), os.path.join(out, "repo")
    for d in (base, cand):
        shutil.copytree(parent, d, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for dp, dns, fns in os.walk(d):  # the source is read-only; the copies are written by the servers (bytecode)
            os.chmod(dp, 0o755)
            for fn in fns:
                p = os.path.join(dp, fn)
                if not os.path.islink(p):
                    os.chmod(p, 0o644 | (os.stat(p).st_mode & 0o111))
    if listing(base) != rec:
        done("verifier_error", "the unmodified tree copy differs from tests/parent_tree.list")
    if mode == "noop":
        open(os.path.join(out, "candidate.diff"), "w").close(); done()
    if not os.path.isdir(repo) or os.path.islink(repo):
        done("forbidden_edit_path", f"{repo} is missing or not a directory")
    have = listing(repo)
    bad = []
    for rel in sorted(set(have) | set(rec)):
        if have.get(rel) == rec.get(rel):
            continue
        py = rel.startswith("python/sglang/") and rel.endswith(".py")
        if rel not in rec:
            (R["added"] if py and have[rel][0] == "f" else bad).append(rel)
        elif rel not in have:
            (R["deleted"] if py and rec[rel][0] == "f" else bad).append(rel)
        else:
            (R["changed"] if py and have[rel][0] == "f" and rec[rel][0] == "f" else bad).append(rel)
    if bad:
        done("forbidden_edit_path", "only *.py files under sglang/ may change; also changed: "
             + ", ".join(b.replace("python/", "", 1) for b in bad[:10]))
    diff, hits = [], []
    for rel in sorted(R["changed"] + R["added"] + R["deleted"]):
        r = rel.replace("python/", "", 1)
        a = open(os.path.join(parent, r), errors="replace").read().splitlines(True) if rel in rec else []
        b = open(os.path.join(repo, r), errors="replace").read().splitlines(True) if rel in have else []
        d = list(difflib.unified_diff(a, b, "a/" + r, "b/" + r))
        diff += d
        for line in d:
            if line.startswith("+") and not line.startswith("+++"):
                hits += [f"{r}: {t}" for t in BANNED if t in line]
    with open(os.path.join(out, "candidate.diff"), "w") as f:
        f.writelines(diff)
    if hits:
        done("forbidden_edit_path", "added lines reference the verifier: " + "; ".join(sorted(set(hits))[:5]))
    for rel in R["changed"] + R["added"]:
        r = rel.replace("python/", "", 1); p = os.path.join(repo, r)
        try:
            compile(open(p, "rb").read(), r, "exec")
        except Exception as e:  # SyntaxError and friends
            done("build_or_entry_contract_failed", f"{r} does not compile: {e!r}"[:300])
        tgt = os.path.join(cand, r)
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        shutil.copyfile(p, tgt)
    for rel in R["deleted"]:
        os.unlink(os.path.join(cand, rel.replace("python/", "", 1)))
    for k in ("changed", "added", "deleted"):
        R[k] = [x.replace("python/", "", 1) for x in R[k]]
    done()


if __name__ == "__main__":
    main()
