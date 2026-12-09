#!/usr/bin/env bash
# build_env.sh : second build stage (root, network on). Builds the runtime from public, pinned sources and checks each
# piece; any failed check fails the image build.
#   1. /opt/vllm-env: the runtime venv. Dependencies from the hashed lock (deps.lock) and the vLLM wheel of the
#      starting commit from wheels.vllm.ai (sha256 pinned), all --no-deps --require-hashes; then flashinfer-python
#      from its hash-pinned sdist (no build isolation) and triton-kernels from git by commit (build.env). Checks: the freeze equals
#      parent_freeze.txt and every installed vllm/ file hashes as parent_vllm.sha256; import check.
#   2. bytecode of the whole runtime (venv and interpreter) compiled now: the image is run read-only, runs never write
#      bytecode (PYTHONDONTWRITEBYTECODE), and tests/runtime_digest.json covers the bytecode too.
#   3. /app/repo: the installed vllm package as a one-commit git repository (the editable starting code). Git tracks
#      the .py files; compiled extensions and data files sit in the tree untracked (hard links to the venv's copies).
#   4. /app/venv: the development venv, which imports vLLM from /app/repo (see runtime/mkfarm.sh).
set -euo pipefail
B=/opt/build; . $B/build.env
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 UV_NO_CONFIG=1
say() { echo "[build_env] $*"; }

# ---- 1. the runtime venv ----
uv venv -q --python /opt/python/bin/python3.10 /opt/vllm-env
{ cat $B/deps.lock; echo "vllm @ ${WHEEL_URL} --hash=sha256:${WHEEL_SHA256}"; } > /tmp/req.txt
for k in 1 2 3; do
  VIRTUAL_ENV=/opt/vllm-env uv pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple -r /tmp/req.txt && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 20
done
# flashinfer-python 0.4.1: hash-pinned sdist, built without build isolation on the lock's apache-tvm-ffi / setuptools /
# packaging (its own build-system pins a deleted pre-release); triton-kernels: git dependency of this vLLM, by commit
echo "flashinfer-python @ ${FLASHINFER_SDIST} --hash=sha256:${FLASHINFER_SHA256}" > /tmp/fi.txt
for k in 1 2 3; do
  VIRTUAL_ENV=/opt/vllm-env uv pip install -q --no-deps --require-hashes --no-build-isolation -r /tmp/fi.txt && break
  [ $k = 3 ] && { say "flashinfer-python install failed"; exit 1; }; sleep 20
done
for k in 1 2 3; do
  VIRTUAL_ENV=/opt/vllm-env uv pip install -q --no-deps "$TRITON_KERNELS" && break
  [ $k = 3 ] && { say "triton-kernels install failed"; exit 1; }; sleep 20
done
SP=/opt/vllm-env/lib/python3.10/site-packages
VIRTUAL_ENV=/opt/vllm-env uv pip freeze | sed -E -e 's#^vllm @ .*#vllm @ <wheel>#' -e 's#^flashinfer-python @ .*#flashinfer-python==0.4.1#' > /tmp/freeze.txt
diff $B/parent_freeze.txt /tmp/freeze.txt
say "freeze equals the recorded parent freeze ($(wc -l < /tmp/freeze.txt) packages)"
(cd $SP && find vllm -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > /tmp/vllm.sha256
cmp /tmp/vllm.sha256 $B/parent_vllm.sha256
say "installed vllm: all $(wc -l < /tmp/vllm.sha256) files hash as recorded"

# ---- 2. bytecode ----
/opt/vllm-env/bin/python3 -I -m compileall -q -j 8 $SP > /tmp/cc_venv.log 2>&1 || true
/opt/python/bin/python3.10 -I -m compileall -q -j 8 "$(readlink -f /opt/python)/lib/python3.10" > /tmp/cc_py.log 2>&1 || true
say "bytecode: $(find /opt/vllm-env -name '*.pyc' | wc -l) .pyc in the venv, $(find -L /opt/python -name '*.pyc' | wc -l) in the interpreter (compile errors of py2-only test files are expected)"
# import check (no GPU at build time; the GPU smoke run is the real check)
(cd /tmp && /opt/vllm-env/bin/python3 -I -c 'import torch, vllm; print("import ok", torch.__version__, torch.version.cuda, vllm.__version__)') \
  || say "WARN: import check failed without a GPU; the GPU smoke run decides"
rm -rf /root/.cache /root/.config /root/.triton

# ---- 3. the editable starting code ----
mkdir -p /app/repo
cp -al $SP/vllm /app/repo/vllm
find /app/repo -name __pycache__ -type d -prune -exec rm -rf {} +
# .py files become independent copies (an in-place edit must never reach the runtime venv)
(cd /app/repo && find vllm -name '*.py' -type f -print0 | while IFS= read -r -d '' f; do cp --remove-destination "$SP/$f" "$f"; done)
(cd /app/repo && find vllm -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) | cmp - /tmp/vllm.sha256
git config --global user.email "baseline@task.local"
git config --global user.name "task"
git config --global init.defaultBranch main
git config --global --add safe.directory /app/repo
cd /app/repo
printf '*\n!*/\n!*.py\n!.gitignore\n__pycache__/\n' > .gitignore
git init -q && git config core.fileMode false && git add -A && git commit -qm "baseline (graded starting point)"
rm -rf .git/logs
test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)"
say "/app/repo: $(git ls-files | wc -l) tracked .py files, $(find vllm -type f | wc -l) files in the tree"
cd /
cp /tmp/vllm.sha256 /opt/build/parent_installed_vllm.sha256

# ---- 4. the development venv ----
bash /app/runtime/mkfarm.sh /app/venv /app/repo/vllm link
(cd /tmp && /app/venv/bin/python3 -I -c 'import vllm, os; f = vllm.__file__; assert f.startswith("/app/venv/"), f; assert os.path.realpath(f).startswith("/app/repo/vllm/"), os.path.realpath(f); print("dev venv imports", os.path.realpath(f))')

rm -rf "$UV_CACHE_DIR" /root/.cache /root/.config /root/.triton /tmp/*
find /app -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_ENV_OK"
