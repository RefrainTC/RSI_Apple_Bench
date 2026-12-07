#!/usr/bin/env bash
# build_env.sh : run once by environment/Dockerfile (as root, network on). Builds everything the task needs from
# public, pinned sources and checks each piece. Any failed check fails the image build.
#   1. uv 0.11.14 (release tarball, sha256 pinned) and uv-managed CPython 3.10.20 at /opt/python
#   2. /opt/vllm-env: the runtime venv. Every dependency from the hashed lock (deps.lock, --require-hashes, --no-deps)
#      plus vLLM's per-commit wheel (URL + sha256 in pkg.conf). Then: freeze == parent_freeze.txt, every installed vllm
#      file == parent_vllm.sha256 and (if CHECK_FLASHATTN) the vllm_flash_attn files == parent_flashattn.sha256
#   3. /app/hf: the model in the Hugging Face cache layout at a pinned revision, every LFS blob checked against its
#      sha256 name, refs/main pinned (runs resolve the repo id offline)
#   4. /app/repo: the installed vllm package tree as a one-commit git repository (the editable starting code)
#   5. /app/venv: the development venv, which imports vLLM from /app/repo (see runtime/mkfarm.sh)
set -euo pipefail
B=/opt/build
. $B/pkg.conf
UV_VERSION=0.11.14
UV_SHA256=f3b623eb0e6141a7053d571d59a0bdc341e0f238ea8f5f0b4815ddbec9a2a296
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 UV_NO_CONFIG=1
say() { echo "[build_env] $*"; }

# ---- 1. uv and the interpreter ----
curl -fsSL --retry 5 -o /tmp/uv.tgz \
  "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c -
tar -xzf /tmp/uv.tgz -C /tmp
install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv
rm -rf /tmp/uv.tgz /tmp/uv-x86_64-unknown-linux-gnu
uv --version
uv python install 3.10.20
PYBIN=$(uv python find 3.10.20)
ln -sfn "$(dirname "$(dirname "$PYBIN")")" /opt/python
/opt/python/bin/python3.10 -I -c 'import sys; assert sys.version.startswith("3.10.20"), sys.version; print(sys.version)'

# ---- 2. the runtime venv ----
V=/opt/vllm-env; SP=$V/lib/python3.10/site-packages
uv venv -q --python /opt/python/bin/python3.10 $V
{ cat $B/deps.lock; echo "vllm @ ${WHEEL_URL} --hash=sha256:${WHEEL_SHA256}"; } > /tmp/req.txt
for k in 1 2 3; do
  VIRTUAL_ENV=$V uv pip install -q --require-hashes --no-deps --index-url https://pypi.org/simple \
    --exclude-newer "$EXCLUDE_NEWER" -r /tmp/req.txt && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 20
done
rm -f /tmp/req.txt
if [ "${PYAIRPORTS_STUB:-0}" = 1 ]; then
  mkdir -p $SP/pyairports
  printf '# stub: PyPI no longer serves old pyairports releases; outlines only needs the name.\n' > $SP/pyairports/__init__.py
  printf 'AIRPORT_LIST = []\n' > $SP/pyairports/airports.py
fi
VIRTUAL_ENV=$V uv pip freeze | sed -E 's#^vllm @ .*#vllm @ <wheel>#' > /tmp/freeze.txt
diff $B/parent_freeze.txt /tmp/freeze.txt
say "freeze equals the recorded freeze ($(wc -l < /tmp/freeze.txt) packages)"
(cd $SP && find vllm -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > /tmp/vllm.sha256
cmp /tmp/vllm.sha256 $B/parent_vllm.sha256
say "installed vllm: $(wc -l < /tmp/vllm.sha256) files hash as recorded"
if [ "${CHECK_FLASHATTN:-0}" = 1 ]; then
  (cd $SP && find vllm_flash_attn vllm_flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so -type f ! -name '*.pyc' \
     ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) | cmp - $B/parent_flashattn.sha256
  say "vllm_flash_attn: files hash as recorded"
fi
(cd /tmp && $V/bin/python3 -I -c 'import torch, vllm; print("import ok", torch.__version__, torch.version.cuda, vllm.__version__)')
rm -f /tmp/freeze.txt

# ---- 3. the model (Hugging Face cache layout) ----
export HF_HOME=/app/hf HF_HUB_DISABLE_TELEMETRY=1
for k in 1 2 3 4 5 6; do
  (cd /tmp && $V/bin/python3 -I -c \
    'import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2]))' \
    "$MODEL" "$MODEL_REV") && break
  [ $k = 6 ] && { say "model download failed"; exit 1; }; sleep $((30 * k))
done
M=/app/hf/hub/models--${MODEL//\//--}
mkdir -p $M/refs; printf '%s' "$MODEL_REV" > $M/refs/main
for b in $M/blobs/*; do n=$(basename "$b"); [ ${#n} = 64 ] || continue
  [ "$(sha256sum < "$b" | cut -c1-64)" = "$n" ] || { say "blob mismatch $n"; exit 1; }; done
# transformers writes hub/version.txt on its first start; the image is read-only at run time, so write it now
printf 1 > /app/hf/hub/version.txt
rm -rf /app/hf/hub/.locks /app/hf/xet /app/hf/token 2>/dev/null || true
say "model: $(ls $M/snapshots/$MODEL_REV | wc -l) files, $(du -shL $M/snapshots/$MODEL_REV | cut -f1), every LFS blob hashes as its name"

# ---- 4. the editable starting code ----
mkdir -p /app/repo
cp -a $SP/vllm /app/repo/vllm
find /app/repo -name __pycache__ -type d -prune -exec rm -rf {} +
(cd /app/repo && find vllm -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) | cmp - /tmp/vllm.sha256
git config --global user.email "baseline@task.local"
git config --global user.name "task"
git config --global init.defaultBranch main
git config --global --add safe.directory /app/repo
cd /app/repo
# compiled extensions stay in the tree (the dev venv imports it) but out of git: only *.py files may change anyway
printf '__pycache__/\n*.pyc\n*.so\n' > .gitignore
git init -q && git config core.fileMode false && git add -A && git commit -qm "baseline (graded starting point)"
rm -rf .git/logs
test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)"
cd /
cp /tmp/vllm.sha256 /opt/build/parent_installed_vllm.sha256
rm -f /tmp/vllm.sha256

# ---- 5. the development venv ----
bash /app/runtime/mkfarm.sh /app/venv /app/repo/vllm link
(cd /tmp && /app/venv/bin/python3 -I -c 'import vllm, os; f = vllm.__file__; assert f.startswith("/app/venv/"), f; assert os.path.realpath(f).startswith("/app/repo/vllm/"), os.path.realpath(f); print("dev venv imports", os.path.realpath(f))')

rm -rf "$UV_CACHE_DIR" /root/.cache /tmp/*
find /app /opt/vllm-env -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_ENV_OK"
