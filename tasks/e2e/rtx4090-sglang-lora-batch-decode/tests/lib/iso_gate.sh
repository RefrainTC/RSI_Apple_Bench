#!/usr/bin/env bash
# iso_gate.sh <tests dir> <parent sglang dir> <candidate sglang dir> <out dir> : the ISO harness's content gate
# (snapshot_gate.sh without its workspace snapshot and pristine-manifest steps, which candidate.py and
# tests/parent_tree.sha256 do here). Both trees are laid out as ISO workspaces (<x>/repo/sglang/**.py), then:
#   kernel_gate.py  (no native / GPU / binary files, no edits to files that define Triton/jit kernels, banned patterns
#                    in added lines)
#   lock_check.py   (gate.json "locked": files that may not change)
#   p2_gate_rules.py (rules on the unified diff; gate.json "gate_protect": engine-setting lines that may not be added,
#                    changed or removed)
# exit 0 pass / 1 reject / 2 error. Output: <out>/{gate.json, lock.json, p2_rules.json, changes.patch}.
set -uo pipefail
T=$1; PAR=$2; CAN=$3; D=$4; PY=/opt/python/bin/python3.10; H=$T/iso/harness
rm -rf "$D"; mkdir -p "$D/p/repo" "$D/c/repo"
( cd "$(dirname "$PAR")" && find sglang -name '*.py' -not -path '*/__pycache__/*' -print0 | xargs -0 cp --parents -t "$D/p/repo" ) || exit 2
( cd "$(dirname "$CAN")" && find sglang -name '*.py' -not -path '*/__pycache__/*' -print0 | xargs -0 cp --parents -t "$D/c/repo" ) || exit 2
G() { "$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2], ""); print(" ".join(v) if isinstance(v, list) else v)' "$T/gate.json" "$1"; }
LOCKED=$(G locked); PROTECT=$(G gate_protect)
"$PY" -I $H/kernel_gate.py --pristine "$D/p" --candidate "$D/c" --json "$D/gate.json" --stage "$D/stage" --patch "$D/changes.patch"
g=$?; [ $g -ne 0 ] && { echo "GATE REJECT (kernel_gate rc=$g)"; exit 1; }
"$PY" -I $H/lock_check.py --stage "$D/stage" --locked "$LOCKED" --json "$D/lock.json" || { echo "GATE REJECT (locked file changed)"; exit 1; }
"$PY" -I $H/p2_gate_rules.py --patch "$D/changes.patch" ${PROTECT:+--protect "$PROTECT"} --json "$D/p2_rules.json" \
  || { echo "GATE REJECT (rules on the diff)"; exit 1; }
echo "GATE PASS"; exit 0
