#!/usr/bin/env bash
# build_base.sh : run once by environment/Dockerfile (as root, network on). The part of the image shared by the
# SGLang serving tasks of this family (the file and deps_common.lock are byte-identical across them, so the layers are
# shared). Every check that fails, fails the image build.
#   1. uv 0.11.14 (release tarball, sha256 pinned) and uv-managed CPython 3.12.13 at /opt/python
#   2. /opt/venv: the runtime environment. Every dependency from the hashed lock deps_common.lock (pip, --no-deps,
#      --require-hashes; PyPI plus the two public wheel indexes the lock's local versions need). SGLang itself is NOT
#      installed: each server imports it from the tree under test through PYTHONPATH.
set -euo pipefail
B=/opt/base
UV_VERSION=0.11.14
UV_SHA256=f3b623eb0e6141a7053d571d59a0bdc341e0f238ea8f5f0b4815ddbec9a2a296
export PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR=/tmp/uv-cache UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_PREFERENCE=only-managed \
       PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=10 PIP_TIMEOUT=120
say() { echo "[build_base] $*"; }
command -v gcc >/dev/null || { say "no C compiler in the base image (Triton needs one)"; exit 1; }

curl -fsSL --retry 5 -o /tmp/uv.tgz "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz"
echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c -
tar -xzf /tmp/uv.tgz -C /tmp && install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv
rm -rf /tmp/uv.tgz /tmp/uv-x86_64-unknown-linux-gnu
uv python install 3.12.13
ln -sfn "$(dirname "$(dirname "$(uv python find 3.12.13)")")" /opt/python
/opt/python/bin/python3.12 -I -c 'import sys; assert sys.version.startswith("3.12.13"), sys.version; print(sys.version)'

/opt/python/bin/python3.12 -m venv /opt/venv
for k in 1 2 3; do
  /opt/venv/bin/python -m pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple \
    --extra-index-url https://docs.sglang.ai/whl/cu129/ --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r $B/deps_common.lock && break
  [ $k = 3 ] && { say "dependency install failed"; exit 1; }; sleep 45
done
/opt/venv/bin/python -m pip freeze --all | LC_ALL=C sort > /tmp/freeze.txt
grep -E '^[A-Za-z0-9._-]+==' $B/deps_common.lock | sed 's/ .*//' | sed -E 's/===?/==/' | tr 'A-Z_' 'a-z-' | LC_ALL=C sort > /tmp/want.txt
tr 'A-Z_' 'a-z-' < /tmp/freeze.txt | LC_ALL=C sort > /tmp/have.txt
missing=$(LC_ALL=C comm -23 /tmp/want.txt /tmp/have.txt | wc -l)
[ "$missing" = 0 ] || { say "pins not installed as locked:"; LC_ALL=C comm -23 /tmp/want.txt /tmp/have.txt | head; exit 1; }
(cd /tmp && /opt/venv/bin/python -I -c 'import importlib.util as u, sys; sys.exit(0 if u.find_spec("sglang") is None else 1)') \
  || { say "an sglang package is importable from the venv; the tree under test would be shadowed"; exit 1; }
(cd /tmp && /opt/venv/bin/python -I -c 'import torch, triton; print("torch", torch.__version__, torch.version.cuda, "triton", triton.__version__)')
{ /opt/venv/bin/python -m pip check || true; } > /opt/base/pip_check.txt 2>&1
say "venv: $(wc -l < /tmp/want.txt) locked pins installed; pip check: $(wc -l < /opt/base/pip_check.txt) lines (recorded)"
rm -rf "$UV_CACHE_DIR" /root/.cache /tmp/*
find /opt/venv /opt/uv-python -name __pycache__ -type d -prune -exec rm -rf {} +
say "BUILD_BASE_OK"
