#!/usr/bin/env bash
# fetch_model.sh : first build stage (root, network on). Installs uv (release tarball, sha256 pinned) and uv-managed
# CPython at /opt/python, then downloads the model at its pinned revision with huggingface_hub from a throwaway venv
# (model_tools.lock: a hashed subset of the runtime lock) and checks every model file against model.sha256.
# A separate stage, so that a change to the runtime build does not download the model again.
set -euo pipefail
B=/opt/build; . $B/build.env
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 UV_NO_CONFIG=1
say() { echo "[fetch_model] $*"; }
curl -fsSL --retry 5 -o /tmp/uv.tgz \
  "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c -
tar -xzf /tmp/uv.tgz -C /tmp && install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv
rm -rf /tmp/uv.tgz /tmp/uv-x86_64-unknown-linux-gnu
uv python install "$PYTHON_VERSION"
PYBIN=$(uv python find "$PYTHON_VERSION")
ln -sfn "$(dirname "$(dirname "$PYBIN")")" /opt/python
/opt/python/bin/python3.12 -I -c 'import sys; assert sys.version.startswith(sys.argv[1]), sys.version; print(sys.version)' "$PYTHON_VERSION"
uv venv -q --python /opt/python/bin/python3.12 /tmp/hfv
for k in 1 2 3; do
  VIRTUAL_ENV=/tmp/hfv uv pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple -r $B/model_tools.lock && break
  [ $k = 3 ] && { say "tool install failed"; exit 1; }; sleep 20
done
mkdir -p "$MODEL_DIR"
for k in 1 2 3 4 5 6; do
  (cd /tmp && HF_HUB_DISABLE_TELEMETRY=1 /tmp/hfv/bin/python3 -I -c \
    'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' \
    "$MODEL" "$MODEL_REV" "$MODEL_DIR") && break
  [ $k = 6 ] && { say "model download failed"; exit 1; }; sleep $((30 * k))
done
rm -rf "$MODEL_DIR/.cache"
(cd "$MODEL_DIR" && sha256sum -c --quiet $B/model.sha256)
test "$(cd "$MODEL_DIR" && find . -type f | wc -l)" = "$(wc -l < $B/model.sha256)"
printf '%s\n' "$MODEL_REV" > /opt/build/model_revision.txt
say "model $MODEL @ $MODEL_REV: $(du -sh "$MODEL_DIR" | cut -f1), every file hashes as recorded"
rm -rf /tmp/hfv "$UV_CACHE_DIR" /root/.cache /tmp/*
say FETCH_MODEL_OK
