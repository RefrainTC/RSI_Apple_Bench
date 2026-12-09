#!/usr/bin/env bash
# build_env.sh : run once by environment/Dockerfile (as root, network on). Builds everything the task needs from
# public, pinned sources and checks each piece. Any failed check fails the image build.
#   1. uv 0.11.14 (release tarball, sha256 pinned) and uv-managed CPython 3.10.20 at /opt/python
#   2. /opt/sgl-env: the runtime venv. Every dependency from the hashed lock (deps.lock, --require-hashes, --no-deps),
#      then SGLang's python/ package from the commit's source tarball (every recorded source file checked against
#      parent_src.sha256), built by its own setuptools backend with --no-deps. Then: freeze == parent_freeze.txt and
#      every installed sglang file == parent_sgl.sha256
#   3. /app/hf: the model in the Hugging Face cache layout at a pinned revision, every LFS blob checked against its
#      sha256 name, refs/main pinned (runs resolve the repo id offline)
#   4. /app/lora: two random-weight rank-16 LoRA adapters made by make_lora.py (seeded), checked by sha256
#   5. /app/repo: the installed sglang package tree as a one-commit git repository (the editable starting code)
#   6. /app/venv: the development venv, which imports SGLang from /app/repo (see runtime/mkfarm.sh)
set -euo pipefail
B=/opt/build
. $B/pkg.conf
UV_VERSION=0.11.14
UV_SHA256=f3b623eb0e6141a7053d571d59a0bdc341e0f238ea8f5f0b4815ddbec9a2a296
# TZ=UTC: uv reads the dependency cutoff date in local time
export TZ=UTC PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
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
V=/opt/sgl-env; SP=$V/lib/python3.10/site-packages
uv venv -q --python /opt/python/bin/python3.10 $V
for k in 1 2 3; do
  VIRTUAL_ENV=$V uv pip install -q --require-hashes --no-deps --index-url https://pypi.org/simple \
    --exclude-newer "$EXCLUDE_NEWER" -r $B/deps.lock && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 20
done
S=/tmp/sglsrc; mkdir -p $S
for k in 1 2 3 4 5; do curl -fsSL -o /tmp/sgl.tgz "$SGL_URL" && break; [ $k = 5 ] && { say "source download failed"; exit 1; }; sleep 20; done
tar -C $S --strip-components=1 --wildcards -xzf /tmp/sgl.tgz "sglang-*/python/*"; rm -f /tmp/sgl.tgz
# the recorded source list omits the files whose names contain spaces; the installed-file check below covers all
(cd $S && sha256sum --quiet -c $B/parent_src.sha256)
say "source: $(wc -l < $B/parent_src.sha256) recorded files match"
for k in 1 2 3; do
  VIRTUAL_ENV=$V uv pip install -q --no-deps --index-url https://pypi.org/simple --exclude-newer "$EXCLUDE_NEWER" "$S/python" && break
  [ $k = 3 ] && { say "sglang build failed"; exit 1; }; sleep 20
done
rm -rf $S
VIRTUAL_ENV=$V uv pip freeze | sed -E 's#^sglang @ .*#sglang @ <local>#' > /tmp/freeze.txt
diff $B/parent_freeze.txt /tmp/freeze.txt
say "freeze equals the recorded freeze ($(wc -l < /tmp/freeze.txt) packages)"
(cd $SP && find sglang -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > /tmp/sgl.sha256
cmp /tmp/sgl.sha256 $B/parent_sgl.sha256
say "installed sglang: $(wc -l < /tmp/sgl.sha256) files hash as recorded"
(cd /tmp && $V/bin/python3 -I -c 'import torch, sglang; print("import ok", torch.__version__, torch.version.cuda, sglang.__version__)')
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
test -f "$M/blobs/$MODEL_SAFETENSORS_SHA256"
# the runs are read-only at run time: create what transformers would create on its first start
printf 1 > /app/hf/hub/version.txt
mkdir -p /app/hf/modules && touch /app/hf/modules/__init__.py
rm -rf /app/hf/hub/.locks /app/hf/xet /app/hf/token 2>/dev/null || true
say "model: $(ls $M/snapshots/$MODEL_REV | wc -l) files, $(du -shL $M/snapshots/$MODEL_REV | cut -f1), every LFS blob hashes as its name"

# ---- 4. the LoRA adapters ----
for spec in $LORA_SPECS; do
  IFS=: read -r d seed sha <<< "$spec"
  (cd /tmp && $V/bin/python3 -I $B/make_lora.py /app/lora/$d $LORA_ARGS $seed)
  [ "$(sha256sum < /app/lora/$d/adapter_model.safetensors | cut -c1-64)" = "$sha" ] || { say "LoRA $d sha256 differs"; exit 1; }
done
say "LoRA adapters: $(ls /app/lora | tr '\n' ' ')hash as recorded"

# ---- 5. the editable starting code ----
mkdir -p /app/repo
cp -a $SP/sglang /app/repo/sglang
find /app/repo -name __pycache__ -type d -prune -exec rm -rf {} +
(cd /app/repo && find sglang -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) | cmp - /tmp/sgl.sha256
git config --global user.email "baseline@task.local"
git config --global user.name "task"
git config --global init.defaultBranch main
git config --global --add safe.directory /app/repo
cd /app/repo
printf '__pycache__/\n*.pyc\n' > .gitignore
git init -q && git config core.fileMode false && git add -A && git commit -qm "baseline (graded starting point)"
rm -rf .git/logs
test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)"
cd /
cp /tmp/sgl.sha256 /opt/build/parent_installed_sgl.sha256
rm -f /tmp/sgl.sha256

# ---- 6. the development venv ----
bash /app/runtime/mkfarm.sh /app/venv /app/repo/sglang link
(cd /tmp && /app/venv/bin/python3 -I -c 'import sglang, os; f = sglang.__file__; assert f.startswith("/app/venv/"), f; assert os.path.realpath(f).startswith("/app/repo/sglang/"), os.path.realpath(f); print("dev venv imports", os.path.realpath(f))')

rm -rf "$UV_CACHE_DIR" /root/.cache /tmp/*
find /app /opt/sgl-env -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_ENV_OK"
