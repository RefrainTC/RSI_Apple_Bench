#!/bin/bash
# run.sh <out> : one run of the task's workload (sgl_b3.py, the ISO package's benchmark, unchanged) in the role's venv
# (PATH set by score_b3.py); the load comes from the environment (tests/gate.json "load" / "correct_load").
OUT=$1; TD=$(dirname "$(readlink -f "$0")")
cd "$OUT" && exec python3 -I "$TD/sgl_b3.py" "$OUT"
