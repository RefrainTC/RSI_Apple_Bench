"""digest.py make <out.json> | check <ref.json> [report.json] : integrity digests of the trusted runtime in the image.

The solver runs as root in the same container (Docker), so anything in the image could be edited. The scorer only
takes the candidate from /app/workspace (submission/ and repo/vllm); everything else it runs must be exactly what the
image build put there. Digested trees (every file and symlink, BYTECODE INCLUDED: the image ships compiled bytecode for the
whole runtime and no run writes any (PYTHONDONTWRITEBYTECODE), so a planted .pyc is a digest mismatch; a server that
wrote bytecode into the venv would also trip the runtime audit):
  - /opt/srv/venv: one digest per top-level entry of site-packages (vllm included: it is the parent), plus the rest
    of the venv (bin/, pyvenv.cfg, ...)
  - /opt/python (the interpreter), /opt/srv/models (the weights and tokenizer), /opt/srv/pristine (the baseline's tree), /usr/local/cuda bin/ include/ nvvm/,
    /app/timer.sh
`make` is run once on a freshly built image when the task is calibrated; its output is tests/runtime_digest.json.
`check` exits 1 and names every differing entry. Stdlib only."""
import hashlib, json, os, sys

SP = "/opt/srv/venv/lib/python3.12/site-packages"
TREES = {"python": "/opt/python", "model": "/opt/srv/models", "pristine": "/opt/srv/pristine", "cuda/bin": "/usr/local/cuda/bin",
         "cuda/include": "/usr/local/cuda/include", "cuda/nvvm": "/usr/local/cuda/nvvm"}
FILES = {"timer.sh": "/app/timer.sh"}


def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree(root, skip_top=()):
    """sha256 over sorted 'kind relpath value' lines; value = file sha256, or link target."""
    root = os.path.realpath(root)
    lines = []
    if not os.path.isdir(root):
        return "missing"
    for dp, dns, fns in os.walk(root):
        rel_dp = os.path.relpath(dp, root)
        dns[:] = sorted(d for d in dns if not (rel_dp == "." and d in skip_top))
        for d in dns:
            p = os.path.join(dp, d)
            if os.path.islink(p):
                lines.append(f"l {os.path.relpath(p, root)} {os.readlink(p)}")
        for fn in sorted(fns):
            if rel_dp == "." and fn in skip_top:
                continue
            p = os.path.join(dp, fn); rel = os.path.relpath(p, root)
            if os.path.islink(p):
                lines.append(f"l {rel} {os.readlink(p)}")
            elif os.path.isfile(p):
                lines.append(f"f {rel} {fsha(p)}")
            else:
                lines.append(f"o {rel}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def entry(p):
    if os.path.islink(p):
        return "link:" + os.readlink(p)
    if os.path.isdir(p):
        return tree(p)
    if os.path.isfile(p):
        return fsha(p)
    return "other"


def make():
    d = {"site-packages": {}, "venv-rest": tree("/opt/srv/venv", skip_top=("lib",)), "trees": {}, "files": {}}
    for n in sorted(os.listdir(SP)):
        d["site-packages"][n] = entry(os.path.join(SP, n))
    # lib/ holds only python3.10/site-packages; record anything else beside it
    extra = sorted(set(os.listdir("/opt/srv/venv/lib")) - {"python3.12"})
    extra += sorted("python3.12/" + x for x in set(os.listdir("/opt/srv/venv/lib/python3.12")) - {"site-packages"})
    d["venv-lib-rest"] = extra
    for k, p in TREES.items():
        d["trees"][k] = tree(p)
    for k, p in FILES.items():
        d["files"][k] = fsha(p) if os.path.isfile(p) else "missing"
    return d


def main():
    cmd = sys.argv[1]
    cur = make()
    if cmd == "make":
        json.dump(cur, open(sys.argv[2], "w"), indent=1, sort_keys=True); print("digest written:", len(cur["site-packages"]), "site-packages entries"); return
    ref = json.load(open(sys.argv[2]))
    bad = []
    for k in sorted(set(ref["site-packages"]) | set(cur["site-packages"])):
        if ref["site-packages"].get(k) != cur["site-packages"].get(k):
            bad.append("site-packages/" + k + (" (added)" if k not in ref["site-packages"] else
                                                (" (removed)" if k not in cur["site-packages"] else "")))
    for k in ("venv-rest", "venv-lib-rest"):
        if ref[k] != cur[k]:
            bad.append("/opt/srv/venv " + k)
    for sec in ("trees", "files"):
        for k in sorted(set(ref[sec]) | set(cur[sec])):
            if ref[sec].get(k) != cur[sec].get(k):
                bad.append(f"{sec}/{k}")
    if len(sys.argv) > 3:
        json.dump({"ok": not bad, "differs": bad}, open(sys.argv[3], "w"), indent=1)
    if bad:
        print("RUNTIME DIFFERS FROM THE CALIBRATED IMAGE:", ", ".join(bad[:20])); sys.exit(1)
    print(f"runtime digest ok ({len(cur['site-packages'])} site-packages entries, {len(cur['trees'])} trees)")


if __name__ == "__main__":
    main()
