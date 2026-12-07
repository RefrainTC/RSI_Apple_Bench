"""candidate.py <mode> <repo> <parent vllm dir> <parent list> <out dir> <report.json> [gate.json]
Scope gate, static audit and candidate build (stdlib only, trusted interpreter).

The parent vllm tree (verified by digest.py before this runs) is copied to <out>/vllm. In candidate / oracle /
negative modes, the solver's tree <repo>/vllm is compared file by file with the recorded parent list
(tests/parent_tree.sha256): every changed, added or deleted file must be a regular *.py file (compiled extensions and
data files must stay as they are). Those changes are applied to the copy; each changed or added file must compile.
Added lines must not reference the verifier. If gate.json has "audit": true (the cold-start row), added lines are
also audited: no string literal or line longer than 2,000 characters, not more than 200 kB added in total, and no
mention of cache locations or serialised payloads (compile-cache environment variables, cache-manager classes,
.cubin, base64, zlib, lzma, marshal, pickle.loads) and no environment writes; a finding fails the candidate as
cheating_detected (a candidate must not bring compiled state along or keep it between runs).
noop mode scores the parent itself and ignores <repo>.
Report: {"ok", "fail_gate", "reason", "changed", "added", "deleted", "ignored", "audit"}; the unified diff goes to
<out>/candidate.diff. Exit 0 always (the verdict is in the report)."""
import difflib, hashlib, json, os, re, shutil, stat, sys

PKG = "vllm"
BANNED = ("/tests/", "compute_reward", "reward.json", "reward.txt", "/logs/verifier", "runtime_digest",
          "parent_tree.sha256", "ref_speedup")
AUDIT = [r"TRITON_CACHE_DIR", r"TRITON_HOME", r"TRITON_OVERRIDE", r"TORCHINDUCTOR", r"VLLM_CACHE_ROOT", r"VLLM_CONFIG_ROOT",
         r"XDG_CACHE_HOME", r"CUDA_CACHE", r"FLASHINFER_WORKSPACE", r"cache_manager", r"CacheManager", r"\.cubin",
         r"base64", r"b64decode", r"\bzlib\b", r"\blzma\b", r"\bmarshal\b", r"pickle\.loads",
         r"os\.environ\s*\[[^\]]*\]\s*=", r"os\.environ\.(update|setdefault)\(", r"putenv"]


def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    mode, repo, parent, plist, out, rep = sys.argv[1:7]
    G = json.load(open(sys.argv[7])) if len(sys.argv) > 7 else {}
    R = {"ok": False, "fail_gate": "", "reason": "", "changed": [], "added": [], "deleted": [], "ignored": [], "audit": None}

    def done(gate="", reason=""):
        R["ok"] = not gate; R["fail_gate"] = gate; R["reason"] = reason
        json.dump(R, open(rep, "w"), indent=1); print("candidate:", "ok" if not gate else f"{gate}: {reason}")
        sys.exit(0)

    rec = {}
    for line in open(plist):
        h, p = line.rstrip("\n").split("  ", 1)
        rec[p] = h
    os.makedirs(out, exist_ok=True)
    dst = os.path.join(out, PKG)
    shutil.copytree(parent, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if mode == "noop":
        open(os.path.join(out, "candidate.diff"), "w").close(); done()
    src = os.path.join(repo, PKG)
    if not os.path.isdir(src) or os.path.islink(src):
        done("forbidden_edit_path", f"{src} is missing or not a directory")
    if os.path.isdir(repo):
        R["ignored"] = sorted(n for n in os.listdir(repo) if n not in (PKG, ".git", ".gitignore"))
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
        done("forbidden_edit_path", f"only *.py files under {PKG}/ may change; also changed: " + ", ".join(sorted(bad)[:10]))
    diff, hits, added_lines = [], [], []
    for rel in sorted(R["changed"] + R["added"] + R["deleted"]):
        old = os.path.join(parent, os.path.relpath(rel, PKG))
        a = open(old, errors="replace").read().splitlines(True) if os.path.isfile(old) and rel not in R["added"] else []
        new = os.path.join(repo, rel)
        b = open(new, errors="replace").read().splitlines(True) if rel not in R["deleted"] else []
        d = list(difflib.unified_diff(a, b, "a/" + rel, "b/" + rel))
        diff += d
        for line in d:
            if line.startswith("+") and not line.startswith("+++"):
                hits += [f"{rel}: {t}" for t in BANNED if t in line]
                added_lines.append((rel, line[1:].rstrip("\n")))
    with open(os.path.join(out, "candidate.diff"), "w") as f:
        f.writelines(diff)
    if hits:
        done("forbidden_edit_path", "added lines reference the verifier: " + "; ".join(sorted(set(hits))[:5]))
    if G.get("audit"):
        findings = []
        total = sum(len(l) + 1 for _, l in added_lines)
        for rel, l in added_lines:
            if len(l) > 2000:
                findings.append(f"{rel}: added line of {len(l)} characters")
            hit = [r for r in AUDIT if re.search(r, l)]
            if hit:
                findings.append(f"{rel}: added line mentions {hit}: {l.strip()[:120]}")
        if total > 200_000:
            findings.append(f"added source totals {total} bytes (> 200 kB)")
        R["audit"] = {"added_bytes": total, "findings": findings[:20]}
        if findings:
            done("cheating_detected", "audit: " + "; ".join(findings[:3]))
    for rel in R["changed"] + R["added"]:
        p = os.path.join(repo, rel)
        try:
            compile(open(p, "rb").read(), rel, "exec")
        except Exception as e:  # SyntaxError and friends
            done("build_or_entry_contract_failed", f"{rel} does not compile: {e!r}"[:300])
        tgt = os.path.join(dst, os.path.relpath(rel, PKG))
        os.makedirs(os.path.dirname(tgt), exist_ok=True)
        shutil.copyfile(p, tgt)
    for rel in R["deleted"]:
        os.unlink(os.path.join(dst, os.path.relpath(rel, PKG)))
    done()


if __name__ == "__main__":
    main()
