#!/usr/bin/env bash
# mkfarm.sh <dest venv> <vllm package dir> <link|copy> [base venv]
# Makes a light venv that runs on the base venv's packages (default /opt/vllm-env) but imports vLLM from the given
# package directory. Every top-level entry of the base site-packages except vllm/ is symlinked in, __pycache__
# included (Python looks for a top-level module's bytecode next to the link; without it, the first run in the venv
# would compile and write it); console scripts are copied with their interpreter line pointed at the new venv; vllm/
# is a symlink to the given directory (link) or a copy of it without bytecode (copy). Nothing in the base venv is
# written.
set -euo pipefail
DEST=$1; SRC=$2; HOW=$3; BASE=${4:-/opt/vllm-env}
PYV=python3.10
[ -d "$SRC" ] || { echo "mkfarm: no package dir $SRC" >&2; exit 1; }
[ ! -e "$DEST" ] || { echo "mkfarm: $DEST exists" >&2; exit 1; }
/opt/python/bin/$PYV -I -m venv --without-pip "$DEST"
BSP=$BASE/lib/$PYV/site-packages; DSP=$DEST/lib/$PYV/site-packages
for e in "$BSP"/* "$BSP"/.[!.]*; do
  [ -e "$e" ] || [ -L "$e" ] || continue
  n=$(basename "$e")
  case "$n" in vllm) continue;; esac   # __pycache__ too: top-level modules use the base's precompiled bytecode
  ln -s "$e" "$DSP/$n"
done
case "$HOW" in
  link) ln -s "$(readlink -f "$SRC")" "$DSP/vllm";;
  copy) cp -a "$SRC" "$DSP/vllm"; find "$DSP/vllm" -name __pycache__ -type d -prune -exec rm -rf {} +;;
  *) echo "mkfarm: mode must be link or copy" >&2; exit 1;;
esac
for e in "$BASE"/bin/*; do
  n=$(basename "$e")
  [ -e "$DEST/bin/$n" ] || [ -L "$DEST/bin/$n" ] && continue
  case "$n" in activate*|python*|pip*) continue;; esac
  if [ -f "$e" ] && [ ! -L "$e" ] && head -c 64 "$e" | grep -q "^#!$BASE/bin/python"; then
    sed "1s|^#!$BASE/bin/python|#!$DEST/bin/python|" "$e" > "$DEST/bin/$n"; chmod 0755 "$DEST/bin/$n"
  else
    ln -s "$e" "$DEST/bin/$n"
  fi
done
