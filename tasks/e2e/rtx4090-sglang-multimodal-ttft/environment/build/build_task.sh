#!/usr/bin/env bash
# build_task.sh : run once by environment/Dockerfile after build_base.sh (as root, network on). The task's own part:
#   1. the task's remaining locked dependencies (deps_task.lock, hashed) into /opt/venv; the whole lock checked
#   2. /opt/engine-src/python: SGLang's python/ directory at the pinned parent commit, from the source tarball, every
#      file and symlink checked against engine_src.list; kept read-only as the unmodified tree
#   3. /app/model: the model at a pinned revision, weight sha256 checked
#   4. /app/repo: a copy of /opt/engine-src/python as a one-commit git work tree (tag inference_base), the starting code
#   5. (if aiperf.lock exists) /opt/aiperf-venv: the benchmark client, from its hashed lock
# Task facts are in task.conf (sourced).
set -euo pipefail
B=/opt/build
source $B/task.conf   # PARENT MODEL MODEL_REV MODEL_SHA256 (path=sha pairs)
export PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=10 PIP_TIMEOUT=120
say() { echo "[build_task] $*"; }

# ---- 1. task dependencies ----
for k in 1 2 3; do
  /opt/venv/bin/python -m pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple \
    --extra-index-url https://docs.sglang.ai/whl/cu129/ --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r $B/deps_task.lock && break
  [ $k = 3 ] && { say "task dependency install failed"; exit 1; }; sleep 45
done
/opt/venv/bin/python -m pip freeze --all | tr 'A-Z_' 'a-z-' | LC_ALL=C sort > /tmp/have.txt
sed -E 's/===?/==/' $B/lock_pins.txt | tr 'A-Z_' 'a-z-' | LC_ALL=C sort > /tmp/want.txt
[ -z "$(LC_ALL=C comm -23 /tmp/want.txt /tmp/have.txt)" ] || { say "lock not satisfied:"; LC_ALL=C comm -23 /tmp/want.txt /tmp/have.txt; exit 1; }
say "all $(wc -l < /tmp/want.txt) pins of the task's lock are installed at their versions"
cp /tmp/have.txt /opt/build/venv_freeze.txt

# ---- 2. the unmodified engine tree ----
mkdir -p /tmp/src && cd /tmp/src
curl -fsSL --retry 5 -o parent.tgz "https://codeload.github.com/sgl-project/sglang/tar.gz/${PARENT}"
tar --strip-components=1 --wildcards -xzf parent.tgz "sglang-*/python/*" && rm -f parent.tgz
( cd /tmp/src && { find python -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sed 's/^/f /';
                   find python -type l | LC_ALL=C sort | while read -r l; do echo "l $(readlink "$l")  $l"; done; } ) > /tmp/src.list
cmp /tmp/src.list $B/engine_src.list || { say "engine source differs from engine_src.list"; exit 1; }
say "engine python/: $(wc -l < /tmp/src.list) entries as recorded"
mkdir -p /opt/engine-src && mv /tmp/src/python /opt/engine-src/python && cd / && rm -rf /tmp/src
chmod -R a-w /opt/engine-src

# ---- 3. the model ----
for k in 1 2 3 4 5 6; do
  (cd /tmp && HF_HUB_DISABLE_TELEMETRY=1 /opt/venv/bin/python -I -c \
    'import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir="/app/model")' \
    "$MODEL" "$MODEL_REV") && break
  [ $k = 6 ] && { say "model download failed"; exit 1; }; sleep $((30 * k))
done
rm -rf /app/model/.cache
for pair in $MODEL_SHA256; do
  f=${pair%%=*}; h=${pair#*=}
  echo "$h  /app/model/$f" | sha256sum -c --quiet - || { say "model file $f differs"; exit 1; }
done
printf '%s %s\n' "$MODEL" "$MODEL_REV" > /opt/build/model_revision.txt
say "model: $(du -sh /app/model | cut -f1)"

# ---- 4. the editable starting code ----
mkdir -p /app/repo && cp -a /opt/engine-src/python/. /app/repo/ && chmod -R u+w /app/repo
git config --global user.email "baseline@task.local"; git config --global user.name "task"
git config --global init.defaultBranch main; git config --global --add safe.directory /app/repo
cd /app/repo
printf '__pycache__/\n*.pyc\n' > .gitignore
git init -q && git config core.fileMode false && git config gc.auto 0 && git add -A && git commit -qm "baseline (graded starting point)"
git tag inference_base
rm -rf .git/logs
test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)"
cd /

# ---- 5. the benchmark client (streaming task only) ----
if [ -f $B/aiperf.lock ]; then
  /opt/python/bin/python3.12 -m venv /opt/aiperf-venv
  for k in 1 2 3; do
    /opt/aiperf-venv/bin/python -m pip install -q --no-deps --require-hashes --index-url https://pypi.org/simple -r $B/aiperf.lock && break
    [ $k = 3 ] && { say "aiperf install failed"; exit 1; }; sleep 45
  done
  /opt/aiperf-venv/bin/python -I -c 'import importlib.metadata as m; assert m.version("aiperf") == "0.12.0"'
  (cd /tmp && /opt/aiperf-venv/bin/aiperf --version) || true
  say "aiperf venv ready"
fi

rm -rf /root/.cache /tmp/*
find /opt/venv /opt/uv-python /app -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
[ -d /opt/aiperf-venv ] && find /opt/aiperf-venv -name __pycache__ -type d -prune -exec rm -rf {} + || true
say "BUILD_TASK_OK"
