#!/usr/bin/env bash
# fetch_model.sh : first build stage (root, network on). Installs uv 0.11.14 (release tarball, sha256 pinned) and
# uv-managed CPython 3.10.20 at /opt/python, then downloads the model at its pinned revision into /app/model with
# huggingface_hub from a throwaway venv (model_tools.lock: a hashed subset of the runtime lock), checks the sha256 of
# its LFS files and removes the throwaway venv. A separate stage so that a change to the runtime build does not
# download the model again.
set -euo pipefail
B=/opt/build; . $B/build.env
UV_VERSION=0.11.14
UV_SHA256=f3b623eb0e6141a7053d571d59a0bdc341e0f238ea8f5f0b4815ddbec9a2a296
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python \
       UV_PYTHON_PREFERENCE=only-managed UV_HTTP_TIMEOUT=300 UV_NO_PROGRESS=1 UV_NO_CONFIG=1
say() { echo "[fetch_model] $*"; }
curl -fsSL --retry 5 -o /tmp/uv.tgz \
  "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c -
tar -xzf /tmp/uv.tgz -C /tmp && install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv
rm -rf /tmp/uv.tgz /tmp/uv-x86_64-unknown-linux-gnu
uv python install 3.10.20
PYBIN=$(uv python find 3.10.20)
ln -sfn "$(dirname "$(dirname "$PYBIN")")" /opt/python
/opt/python/bin/python3.10 -I -c 'import sys; assert sys.version.startswith("3.10.20"), sys.version; print(sys.version)'
uv venv -q --python /opt/python/bin/python3.10 /tmp/hfv
for k in 1 2 3; do
  VIRTUAL_ENV=/tmp/hfv uv pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple -r $B/model_tools.lock && break
  [ $k = 3 ] && { say "tool install failed"; exit 1; }; sleep 20
done
for k in 1 2 3 4 5 6; do
  (cd /tmp && HF_HUB_DISABLE_TELEMETRY=1 /tmp/hfv/bin/python3 -I -c \
    'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir="/app/model")' \
    "$MODEL" "$MODEL_REV") && break
  [ $k = 6 ] && { say "model download failed"; exit 1; }; sleep $((30 * k))
done
rm -rf /app/model/.cache
(cd /app/model && find . -type f -print0 | xargs -0 sha256sum) > /tmp/model.sha256
for h in $MODEL_LFS; do grep -q "^$h " /tmp/model.sha256 || { say "model file with sha256 $h missing"; exit 1; }; done
printf '%s\n' "$MODEL_REV" > /opt/build/model_revision.txt
say "model $MODEL @ $MODEL_REV: $(du -sh /app/model | cut -f1), $(wc -l < /tmp/model.sha256) files, LFS hashes ok"
rm -rf /tmp/hfv "$UV_CACHE_DIR" /root/.cache /tmp/*
say FETCH_MODEL_OK
