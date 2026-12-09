#!/usr/bin/env bash
# dev_bench.sh [--pairs N] [--tree DIR] [--workloads LIST] : time your working tree against the unmodified tree, for
# your own use. Runs the task's own benchmark, /app/workspace/public/run_benchmark.py (one server per call, every
# workload point driven with aiperf, the scored client and flags), alternately on the unmodified tree and on yours:
# unmodified, yours, yours, unmodified, ... (--pairs N, default 1). For each pair it prints every point's ratio
# (yours / unmodified generated tokens per second), the geometric mean over the scored points and the guard readings.
# It runs no output checks; the verifier's are described in /app/instruction.md. aiperf draws new prompts on every
# call, as it does in the scored run.
#   --tree DIR     an engine tree (a directory holding sglang/) to time instead of /app/repo
#   --workloads L  all (default), anchor, or a comma-separated list of point names from public/workloads.json
# The unmodified tree is staged from /app/repo's starting commit. The GPU must be otherwise idle. One pair takes
# about 8 minutes. Run files: /tmp/dev_bench/r<n>/.
set -euo pipefail
PAIRS=1; TREE=/app/repo; WL=all
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS=$2; shift;;
    --tree) TREE=$2; shift;;
    --workloads) WL=$2; shift;;
    -h|--help) sed -n '2,13p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac; shift
done
[ -d "$TREE/sglang" ] || { echo "--tree must hold an sglang/ package"; exit 2; }
ROOT=/tmp/dev_bench; mkdir -p $ROOT
N=$(ls $ROOT | grep -c '^r[0-9]' || true); RUN=$ROOT/r$((N + 1)); mkdir -p $RUN/ws $RUN/home $RUN/tmp $RUN/base $RUN/out
ln -s /app/model $RUN/ws/model; ln -s /app/workspace/public $RUN/ws/public
git -C /app/repo archive HEAD | tar -x -C $RUN/base
NVL=""; [ -d /.singularity.d/libs ] && NVL=/.singularity.d/libs   # Apptainer --nv binds the host driver here
one() {  # one <tree> <out json> [baseline json]
  ( cd $RUN && env -i HOME=$RUN/home TMPDIR=$RUN/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 TERM=dumb \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin VIRTUAL_ENV=/opt/venv CUDA_HOME=/usr/local/cuda \
    TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    INFB_WORKSPACE=$RUN/ws INFB_VLLM_PYTHON=/opt/venv/bin/python3 INFB_AIPERF_BIN=/opt/aiperf-venv/bin/aiperf \
    INFB_BENCH_PORT=${DEV_PORT_BASE:-34100} INFB_EXTRA_SERVE_ARGS="${INFB_EXTRA_SERVE_ARGS:-}" ${NVL:+LD_LIBRARY_PATH=$NVL} \
    /opt/venv/bin/python3 -I /app/workspace/public/run_benchmark.py --repo "$1" --model /app/model --workloads $WL \
      --output "$2" ${3:+--baseline-json "$3"} ) > "${2%.json}.log" 2>&1 || echo "  run failed: see ${2%.json}.log"
}
for i in $(seq 1 $PAIRS); do
  echo "pair $i:"
  if [ $((i % 2)) = 1 ]; then one $RUN/base $RUN/out/base_$i.json; one "$TREE" $RUN/out/yours_$i.json
  else one "$TREE" $RUN/out/yours_$i.json; one $RUN/base $RUN/out/base_$i.json; fi
  /opt/venv/bin/python3 -I - $RUN/out/base_$i.json $RUN/out/yours_$i.json <<'PY'
import json, math, sys
try:
    b, y = (json.load(open(p)) for p in sys.argv[1:3])
except Exception as e:
    sys.exit(f"  a run left no result ({e}); see the .server.log files next to it")
r, scored = {}, []
for n, d in y.get("points", {}).items():
    bv, yv = (b.get("points", {}).get(n) or {}).get("value"), d.get("value")
    if bv and yv:
        r[n] = (bv / yv) if d.get("lower_is_better") else (yv / bv)
        if d.get("role") == "scored":
            scored.append(r[n])
for n, v in r.items():
    print(f"  {n:32s} {y['points'][n]['role']:6s} ratio (yours vs unmodified, above 1 is better) {v:.4f}")
if scored:
    print(f"  geometric mean over the scored points: {math.exp(sum(map(math.log, scored)) / len(scored)):.4f}")
PY
done
echo "run files: $RUN"
