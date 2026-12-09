#!/usr/bin/env bash
# build_env.sh : run once by environment/Dockerfile (as root, network on). Builds everything the task needs from
# public, pinned sources and checks each piece. Any failed check fails the image build.
#   1. uv 0.11.14 (release tarball, sha256 pinned) and uv-managed CPython 3.10.20 at /opt/python
#   2. /opt/sglang-env: the runtime venv. Dependencies from the hashed lock (deps.lock, --require-hashes);
#      SGLang = python/ of the parent commit's source tarball, every file checked against parent_src.sha256,
#      built with its own pyproject (no Rust extensions), --no-deps. Then: freeze == parent_freeze.txt and every
#      installed sglang file == parent_sgl.sha256 (the generated sglang/_version.py may differ in template only).
#   3. /app/model: Qwen/Qwen2.5-1.5B-Instruct at a pinned revision, weight sha256 checked
#   4. /app/repo: the installed sglang package tree as a one-commit git repository (the editable starting code)
#   5. /app/venv: the development venv, which imports SGLang from /app/repo (see runtime/mkfarm.sh)
set -euo pipefail
B=/opt/build
UV_VERSION=0.11.14
UV_SHA256=f3b623eb0e6141a7053d571d59a0bdc341e0f238ea8f5f0b4815ddbec9a2a296
PARENT=e2b8463c80367730db57d5c38c8835ab326ab468
XNEWER=2026-03-29
MODEL=Qwen/Qwen2.5-1.5B-Instruct
MODEL_REV=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
MODEL_WEIGHTS_SHA256='dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'   # every *.safetensors file, sorted
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 SGLANG_BUILD_RUST_EXTS=none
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
uv venv -q --python /opt/python/bin/python3.10 /opt/sglang-env
for k in 1 2 3; do
  VIRTUAL_ENV=/opt/sglang-env uv pip install -q --no-deps --require-hashes -r $B/deps.lock && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 20
done
mkdir -p /tmp/src && cd /tmp/src
curl -fsSL --retry 5 -o parent.tgz "https://codeload.github.com/sgl-project/sglang/tar.gz/${PARENT}"
tar --strip-components=1 --wildcards -xzf parent.tgz "sglang-*/python/*"
rm -f parent.tgz
sha256sum --quiet -c $B/parent_src.sha256
n_src=$(find python -type f | wc -l); n_ref=$(wc -l < $B/parent_src.sha256)
[ "$n_src" = "$n_ref" ] || { say "source file count $n_src != $n_ref"; exit 1; }
say "parent python/: all $n_src files hash as recorded"
# this tree declares a Rust extension (the gRPC core) in pyproject.toml; no Rust toolchain is assumed and the offline
# engine never imports it, so that block is dropped before the build (the installed sglang files are checked below)
awk 'BEGIN{skip=0} /^\[\[tool.setuptools-rust.ext-modules\]\]/{skip=1; next} skip && /^\[/{skip=0} !skip{print}' python/pyproject.toml > python/pyproject.toml.new && mv python/pyproject.toml.new python/pyproject.toml
VIRTUAL_ENV=/opt/sglang-env uv pip install -q --no-deps --exclude-newer "$XNEWER" /tmp/src/python
cd / && rm -rf /tmp/src
SP=/opt/sglang-env/lib/python3.10/site-packages
VIRTUAL_ENV=/opt/sglang-env uv pip freeze | sed -E 's#^sglang @ .*#sglang @ <local>#' > /tmp/freeze.txt
diff $B/parent_freeze.txt /tmp/freeze.txt
say "freeze equals the recorded parent freeze ($(wc -l < /tmp/freeze.txt) packages)"
(cd $SP && find sglang -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z \
   | xargs -0 sha256sum) > /tmp/sgl.sha256
if ! cmp -s /tmp/sgl.sha256 $B/parent_sgl.sha256; then
  # sglang/_version.py is written by the build backend (setuptools-scm); only its template may differ.
  cmp -s <(grep -v ' sglang/_version.py$' /tmp/sgl.sha256) <(grep -v ' sglang/_version.py$' $B/parent_sgl.sha256)
  v=$(cd /tmp && /opt/sglang-env/bin/python3 -I -c 'import sglang._version as v; print(v.version, v.commit_id)')
  [ "$v" = "0.0.0.dev0 None" ] || { say "unexpected sglang/_version.py: $v"; exit 1; }
fi
say "installed sglang: $(wc -l < /tmp/sgl.sha256) files hash as the recorded parent build"
(cd /tmp && /opt/sglang-env/bin/python3 -I -c 'import torch, sglang; print("import ok", torch.__version__, torch.version.cuda, sglang.__version__)')
rm -f /tmp/freeze.txt

# ---- 3. the model ----
for k in 1 2 3 4 5 6; do
  (cd /tmp && HF_HUB_DISABLE_TELEMETRY=1 /opt/sglang-env/bin/python3 -I -c \
    'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir="/app/model")' \
    "$MODEL" "$MODEL_REV") && break
  [ $k = 6 ] && { say "model download failed"; exit 1; }; sleep $((30 * k))
done
rm -rf /app/model/.cache
got=$(sha256sum /app/model/*.safetensors | cut -c1-64 | LC_ALL=C sort | tr '\n' ' ' | sed 's/ $//')
want=$(printf '%s\n' $MODEL_WEIGHTS_SHA256 | LC_ALL=C sort | tr '\n' ' ' | sed 's/ $//')
[ "$got" = "$want" ] || { say "model weights differ: $got"; exit 1; }
printf '%s\n' "$MODEL_REV" > /opt/build/model_revision.txt
say "model: $(du -sh /app/model | cut -f1)"

# ---- 4. the editable starting code ----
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

# ---- 5. the development venv ----
bash /app/runtime/mkfarm.sh /app/venv /app/repo/sglang link
(cd /tmp && /app/venv/bin/python3 -I -c 'import sglang, os; f = sglang.__file__; assert f.startswith("/app/venv/"), f; assert os.path.realpath(f).startswith("/app/repo/sglang/"), os.path.realpath(f); print("dev venv imports", os.path.realpath(f))')

rm -rf "$UV_CACHE_DIR" /root/.cache /tmp/*
find /app -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_ENV_OK"
