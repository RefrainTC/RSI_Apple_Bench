#!/usr/bin/env bash
# build_env.sh : second build stage (root, network on). Builds the runtime from public, pinned sources and checks each
# piece; any failed check fails the image build.
#   1. /opt/srv/venv: the runtime venv (vLLM 0.19.1 from PyPI, torch 2.10.0+cu128 from the PyTorch index, every
#      other package as recorded), all --no-deps --require-hashes from deps.lock. Check: the installed set equals
#      venv_freeze.txt name for name, version for version.
#   2. bytecode of the venv and the interpreter, compiled now: the image runs read-only, and a server that tried to
#      write bytecode into the venv would trip the scorer's runtime audit.
#   3. /opt/srv/pristine: the unmodified starting point (repo/vllm = the installed vllm package's Python tree, no
#      compiled extensions; submission/ = two comment-only files). Check: every file hashes as pristine.sha256.
#   4. /app/workspace: a copy of it as a one-commit git work tree, the solver's editable starting point.
set -euo pipefail
B=/opt/build; . $B/build.env
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 UV_NO_CONFIG=1
say() { echo "[build_env] $*"; }
V=/opt/srv/venv
SP=$V/lib/python3.12/site-packages

# ---- 1. the runtime venv ----
uv venv -q --python /opt/python/bin/python3.12 $V
for k in 1 2 3; do
  VIRTUAL_ENV=$V uv pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match -r $B/deps.lock && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 20
done
VIRTUAL_ENV=$V uv pip freeze > /tmp/freeze.txt
/opt/python/bin/python3.12 -I - $B/venv_freeze.txt /tmp/freeze.txt <<'PY'
import re, sys
def load(f):
    d = {}
    for ln in open(f):
        ln = ln.strip()
        if not ln or ln.startswith("#") or "==" not in ln:
            continue
        n, v = ln.split("==", 1)
        n = re.sub(r"[-_.]+", "-", n).lower()
        if n not in ("pip", "setuptools", "wheel"):
            d[n] = v.strip()
    return d
ref, got = load(sys.argv[1]), load(sys.argv[2])
bad = [f"missing {n}" for n in sorted(set(ref) - set(got))] + [f"extra {n}" for n in sorted(set(got) - set(ref))] + \
      [f"{n}: {got[n]} != {ref[n]}" for n in sorted(set(ref) & set(got)) if ref[n] != got[n]]
print("\n".join(bad) if bad else f"[build_env] venv equals the recorded freeze ({len(ref)} packages)")
sys.exit(1 if bad else 0)
PY

# ---- 2. bytecode ----
$V/bin/python -I -m compileall -q -j 8 $SP > /tmp/cc_venv.log 2>&1 || true
/opt/python/bin/python3.12 -I -m compileall -q -j 8 "$(readlink -f /opt/python)/lib/python3.12" > /tmp/cc_py.log 2>&1 || true
say "bytecode: $(find $V -name '*.pyc' | wc -l) .pyc in the venv, $(find -L /opt/python -name '*.pyc' | wc -l) in the interpreter"
(cd /tmp && $V/bin/python -I -c 'import torch, vllm; print("[build_env] import ok", torch.__version__, torch.version.cuda, vllm.__version__)') \
  || say "WARN: import check failed without a GPU; the GPU smoke run decides"
# compiled extensions: every library resolves (torch's own libraries are loaded by `import torch` first)
for so in $(find $SP/vllm -name '*.so'); do
  miss=$(LD_LIBRARY_PATH=$SP/torch/lib ldd $so 2>/dev/null | grep "not found" | grep -v "libcuda.so" || true)
  [ -z "$miss" ] || { echo "$miss"; say "unresolved library in $so"; exit 1; }
done

# ---- 3. the pristine starting point ----
P=/opt/srv/pristine
mkdir -p $P/repo/vllm $P/submission
(cd $SP/vllm && tar cf - --exclude='*.so' --exclude='__pycache__' --exclude='*.pyc' .) | (cd $P/repo/vllm && tar xf -)
cat > $P/submission/extra_args.txt <<'X'
# Extra `vllm serve` flags, one per line: "--flag" or "--flag value". Locked flags are rejected.
X
cat > $P/submission/env.txt <<'X'
# Extra environment variables, one per line: NAME=value (VLLM_*, TORCHINDUCTOR_*, NCCL_*, OMP_NUM_THREADS, CUDA_DEVICE_MAX_CONNECTIONS).
X
(cd $P && find . -type f | LC_ALL=C sort | xargs sha256sum) > /tmp/pristine.sha256
cmp /tmp/pristine.sha256 $B/pristine.sha256
say "pristine starting point: all $(wc -l < /tmp/pristine.sha256) files hash as recorded"
chmod -R a-w $P

# ---- 4. the solver's workspace ----
mkdir -p /app/workspace
cp -a $P/submission $P/repo /app/workspace/
chmod -R u+w /app/workspace
git config --global user.email "baseline@task.local"
git config --global user.name "task"
git config --global init.defaultBranch main
git config --global --add safe.directory /app/workspace
cd /app/workspace
printf '__pycache__/\n*.pyc\ndev_runs/\n' > .gitignore
git init -q && git config core.fileMode false && git add -A && git commit -qm "baseline (graded starting point)"
rm -rf .git/logs
test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)"
say "/app/workspace: $(git ls-files | wc -l) tracked files"
cd /

mkdir -p /opt/srv/run /opt/srv/jit
rm -rf "$UV_CACHE_DIR" /root/.cache /root/.config /root/.triton /tmp/*
find /app -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_ENV_OK"
