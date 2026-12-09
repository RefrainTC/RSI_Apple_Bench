#!/usr/bin/env bash
# dev_bench.sh [--pairs N] [--tree DIR] [--seed-base K] : time your working tree against the unmodified SGLang, for your own use.
#   Runs the scored workload's shapes with fewer reps and its own prompt seeds (192 requests, 2 reps, seeds 101-102 by default)
#   alternately on the unmodified engine and on your tree: unmodified, yours, yours, unmodified, ...
#   (--pairs N, default 2). Prints each arm's median rep time, the per-pair ratio (unmodified / yours), and
#   whether the output token counts match. It runs no correctness checks; the verifier's are described in
#   /app/instruction.md. Each run takes about 2-2.5 minutes (two reps of 30-45 s plus engine start-up). The GPU must be otherwise idle.
#   --tree DIR  an sglang package directory to time instead of /app/repo/sglang
#   --seed-base K  prompt seeds K, K+1, ... (default 101; the scored seeds are not in this container)
# Every run uses the same kind of clean environment as the verifier's runs (fresh process environment, offline model,
# per-tree compile caches). Run files: /tmp/dev_bench/r<n>/.
set -euo pipefail
PAIRS=2; TREE=""; SB=101
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS=$2; shift;;
    --tree) TREE=$2; shift;;
    --seed-base) SB=$2; shift;;
    -h|--help) sed -n '2,10p' "$0"; exit 0;;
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
BASE=/opt/sglang-env
NVL=""; [ -d /.singularity.d/libs ] && NVL=/.singularity.d/libs   # Apptainer --nv binds the host driver here
CPUS=$(cat /app/runtime/cpus.txt 2>/dev/null || true)
{ [ -n "$CPUS" ] && taskset -c "$CPUS" true 2>/dev/null; } || CPUS=$(taskset -cp $$ | awk -F': ' '{print $2}')
one() {  # one <tag> <venv> <cache name>
  local out=$RUN/$1 C=$ROOT/cache/$3; mkdir -p $out/home $out/tmp $C
  ( cd $out && env -i HOME=$out/home TMPDIR=$out/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 PATH=$2/bin:/usr/bin:/bin \
    VIRTUAL_ENV=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    SGLANG_PORT_BASE=${DEV_PORT_BASE:-34100} MASTER_PORT=$(( ${DEV_PORT_BASE:-34100} - 50 )) \
    TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton FLASHINFER_WORKSPACE_BASE=$C/fi XDG_CACHE_HOME=$C/xdg \
    M=/app/model N=192 IN=64 OL=2048 REPS=2 LOGPROB=20 SEED_BASE=$SB MEMF=0.80 SGLANG_DISABLE_CUDNN_CHECK=1 \
    SGL_KW='{"attention_backend": "triton", "sampling_backend": "pytorch", "max_running_requests": 256, "disable_radix_cache": true}' \
    ${NVL:+LD_LIBRARY_PATH=$NVL} taskset -c "$CPUS" $2/bin/python3 -I /app/workspace/bench.py $out > $out/stdout.log 2>&1 ) \
    || { echo "run $1 failed; last lines of $out/stdout.log:"; tail -15 $out/stdout.log; exit 1; }
  echo "  $1: $($BASE/bin/python3 -I -c 'import json,sys; print("%.4f s" % json.load(open(sys.argv[1]))["metric_s"])' $out/latency.json)"
}
echo "dev_bench: $PAIRS pair(s), unmodified engine vs $([ -n "$TREE" ] && echo "$TREE" || echo /app/repo/sglang)"
for i in $(seq 1 $PAIRS); do
  if [ $((i % 2)) = 1 ]; then one p${i}_unmodified $BASE base; one p${i}_yours $MINE mine
  else one p${i}_yours $MINE mine; one p${i}_unmodified $BASE base; fi
done
$BASE/bin/python3 -I - $RUN $PAIRS <<'PY'
import json, statistics, sys
run, n = sys.argv[1], int(sys.argv[2])
L = lambda t: json.load(open(f"{run}/{t}/latency.json"))
r = []
for i in range(1, n + 1):
    a, b = L(f"p{i}_unmodified"), L(f"p{i}_yours"); r.append(a["metric_s"] / b["metric_s"])
    same = a["out_tokens_per_rep"] == b["out_tokens_per_rep"]
    print(f"pair {i}: unmodified {a['metric_s']:.4f} s, yours {b['metric_s']:.4f} s, ratio {r[-1]:.3f}, token counts {'equal' if same else 'DIFFER'}")
print(f"median ratio (unmodified / yours): {statistics.median(r):.3f}   run files: {run}")
PY
