#!/usr/bin/env bash
# dev_bench.sh [--pairs N] [--tree DIR] : time your working tree against the unmodified SGLang, for your own use.
#   Runs the task's workload at a smaller size (3 timed calls instead of 5, its own prompt sets: --seed-base 2000;
#   same engine settings, batch and output length) alternately on the unmodified engine and on your tree: unmodified,
#   yours, yours, unmodified, ... (--pairs N, default 2). Prints each run's median call time, the per-pair ratio
#   (unmodified / yours) and how many timed calls produced exactly the same output text as the paired unmodified run
#   (not all do even between two unmodified runs; the token counts must match). It runs none of the verifier's checks
#   (see /app/instruction.md). Each run takes about 40 s (most of it engine start-up). The GPU must be otherwise idle.
#   --tree DIR  an sglang package directory to time instead of /app/repo/sglang
# Every run uses the same kind of clean environment as the verifier's runs (fresh process environment, offline model,
# per-tree compile caches). Run files: /tmp/dev_bench/r<n>/. Load overrides: REPS=..., OL=... in the environment.
set -euo pipefail
PAIRS=2; TREE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS=$2; shift;;
    --tree) TREE=$2; shift;;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac; shift
done
ROOT=/tmp/dev_bench; mkdir -p $ROOT
N=$(ls $ROOT | grep -c '^r[0-9]' || true); RUN=$ROOT/r$((N + 1)); mkdir -p $RUN
if [ -n "$TREE" ]; then
  [ -f "$TREE/__init__.py" ] || { echo "--tree must be an sglang package directory"; exit 2; }
  MINE=$RUN/venv; bash /app/runtime/mkfarm.sh $MINE "$TREE" link
else
  MINE=/app/venv
fi
BASE=/opt/sgl-env
NVL=""; [ -d /.singularity.d/libs ] && NVL=/.singularity.d/libs   # Apptainer --nv binds the host driver here
CPUS=$(cat /app/runtime/cpus.txt 2>/dev/null || true)
{ [ -n "$CPUS" ] && taskset -c "$CPUS" true 2>/dev/null; } || CPUS=$(taskset -cp $$ | awk -F': ' '{print $2}')
one() {  # one <tag> <venv> <cache name>
  local out=$RUN/$1 C=$ROOT/cache/$3; mkdir -p $out/home $out/tmp $C
  ( cd $out && env -i HOME=$out/home TMPDIR=$out/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 PATH=$2/bin:/usr/bin:/bin \
    VIRTUAL_ENV=$2 HF_HOME=/app/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    SGLANG_DISABLE_USAGE_STATS=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID SGLANG_PORT_BASE=${DEV_PORT:-34100} \
    TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton XDG_CACHE_HOME=$C/xdg \
    OL=${OL:-256} REPS=${REPS:-3} \
    ${NVL:+LD_LIBRARY_PATH=$NVL} taskset -c "$CPUS" $2/bin/python3 -I /app/workspace/bench.py --seed-base 2000 --out $out > $out/stdout.log 2>&1 ) \
    || { echo "run $1 failed; last lines of $out/stdout.log:"; tail -15 $out/stdout.log; exit 1; }
  echo "  $1: $(/opt/python/bin/python3.10 -I -c 'import json,sys; print("%.4f s" % json.load(open(sys.argv[1]))["metric_s"])' $out/latency.json)"
}
echo "dev_bench: $PAIRS pair(s), unmodified engine vs $([ -n "$TREE" ] && echo "$TREE" || echo /app/repo/sglang)"
for i in $(seq 1 $PAIRS); do
  if [ $((i % 2)) = 1 ]; then one p${i}_unmodified $BASE base; one p${i}_yours $MINE mine
  else one p${i}_yours $MINE mine; one p${i}_unmodified $BASE base; fi
done
/opt/python/bin/python3.10 -I - $RUN $PAIRS <<'PY'
import json, statistics, sys
run, n = sys.argv[1], int(sys.argv[2])
L = lambda t: json.load(open(f"{run}/{t}/latency.json"))
r = []
for i in range(1, n + 1):
    a, b = L(f"p{i}_unmodified"), L(f"p{i}_yours"); r.append(a["metric_s"] / b["metric_s"])
    same = sum(x == y for x, y in zip(a["out_sha_per_call"], b["out_sha_per_call"]))
    print(f"pair {i}: unmodified {a['metric_s']:.4f} s, yours {b['metric_s']:.4f} s, ratio {r[-1]:.3f}, "
          f"calls with identical output text {same}/{len(a['out_sha_per_call'])}, token counts {'equal' if a['out_tokens_per_call'] == b['out_tokens_per_call'] else 'DIFFER'}")
print(f"median ratio (unmodified / yours): {statistics.median(r):.3f}   run files: {run}")
PY
