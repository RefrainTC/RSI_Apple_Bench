#!/usr/bin/env bash
# dev_bench.sh [--pairs N] [--tree DIR] [--cor] : time your working tree against the unmodified vLLM, for your own use.
#   Runs a smaller version of the scored job (32 requests x 1024 random token ids -> 256 tokens per rep, 2 reps,
#   other prompt seeds; the same engine settings, reasoning parser, JSON schema and logit_bias) alternately on the
#   unmodified engine and on your tree: unmodified, yours, yours, unmodified, ... (--pairs N, default 2). Prints each
#   arm's median rep time, the per-pair ratio (unmodified / yours) and whether the output token counts match. About
#   1 min per run. The GPU must be otherwise idle.
#   --cor       also run the correctness pass (24 chat questions with thinking on, each with the JSON schema, 384
#               tokens) on both and print how many of the 24 outputs are identical (ids and logprobs within 1e-3)
#   --tree DIR  a vllm package directory to time instead of /app/repo/vllm
# Compile caches persist per arm under /tmp/dev_bench/cache (as in scoring, where the unmodified engine's caches
# persist and your runs start from a copy of them). Your tree is byte-compiled first, as the verifier does for both
# trees. Run files: /tmp/dev_bench/r<n>/.
set -euo pipefail
PAIRS=2; TREE=""; COR=0
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS=$2; shift;;
    --tree) TREE=$2; shift;;
    --cor) COR=1;;
    -h|--help) sed -n '2,15p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac; shift
done
ROOT=/tmp/dev_bench; mkdir -p $ROOT
N=$(ls $ROOT | grep -c '^r[0-9]' || true); RUN=$ROOT/r$((N + 1)); mkdir -p $RUN
if [ -n "$TREE" ]; then
  [ -f "$TREE/__init__.py" ] || { echo "--tree must be a vllm package directory"; exit 2; }
  MINE=$RUN/venv; bash /app/runtime/mkfarm.sh $MINE "$TREE" link; SRC=$TREE
else
  MINE=/app/venv; SRC=/app/repo/vllm
fi
/opt/python/bin/python3.10 -I -m compileall -q -j 8 "$SRC" > $RUN/compileall.log 2>&1 || { echo "your tree does not byte-compile:"; grep -m3 -i error $RUN/compileall.log; exit 1; }
BASE=/opt/vllm-env
NVL=""; [ -d /.singularity.d/libs ] && NVL=/.singularity.d/libs   # Apptainer --nv binds the host driver here
CPUS=$(taskset -cp $$ | awk -F': ' '{print $2}')
LLM_KW='{"max_model_len": 2048, "max_num_seqs": 64, "enable_prefix_caching": false, "reasoning_parser": "qwen3"}'
SP_KW='{"logit_bias": {"151667": -100, "151668": -100}, "json_schema": {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}}'
one() {  # one <tag> <venv> <cache name> [CORRECT=1]
  local out=$RUN/$1 C=$ROOT/cache/$3; mkdir -p $out/home $out/tmp $out/cwd $C/{triton,inductor,vllm,xdg,fi,torch}
  ( cd $out/cwd && env -i HOME=$out/home TMPDIR=$out/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 PATH=$2/bin:/usr/bin:/bin \
    VIRTUAL_ENV=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    VLLM_PORT=${DEV_PORT_BASE:-34100} MASTER_PORT=$(( ${DEV_PORT_BASE:-34100} + 50 )) \
    TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor VLLM_CACHE_ROOT=$C/vllm XDG_CACHE_HOME=$C/xdg \
    FLASHINFER_WORKSPACE_BASE=$C/fi TORCH_HOME=$C/torch HF_HOME=$C/xdg/hf \
    M=/app/model N=32 IN=1024 OL=256 REPS=2 SEED_BASE=101 MEMU=0.80 LLM_KW="$LLM_KW" SP_KW="$SP_KW" ${4:-} \
    ${NVL:+LD_LIBRARY_PATH=$NVL TRITON_LIBCUDA_PATH=$NVL} \
    taskset -c "$CPUS" $2/bin/python3 -I /app/workspace/bench.py $out > $out/stdout.log 2>&1 ) \
    || { echo "run $1 failed; last lines of $out/stdout.log:"; tail -15 $out/stdout.log; exit 1; }
  [ -n "${4:-}" ] || echo "  $1: $($BASE/bin/python3 -I -c 'import json,sys; print("%.3f s" % json.load(open(sys.argv[1]))["metric_s"])' $out/latency.json)"
}
echo "dev_bench: $PAIRS pair(s), unmodified vLLM vs $SRC"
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
    print(f"pair {i}: unmodified {a['metric_s']:.3f} s, yours {b['metric_s']:.3f} s, ratio {r[-1]:.3f}, token counts {'equal' if same else 'DIFFER'}")
print(f"median ratio (unmodified / yours): {statistics.median(r):.3f}   run files: {run}")
PY
if [ $COR = 1 ]; then
  one cor_unmodified $BASE base CORRECT=1
  rm -rf $ROOT/cache/mine_cor; cp -a $ROOT/cache/base $ROOT/cache/mine_cor
  one cor_yours $MINE mine_cor CORRECT=1
  $BASE/bin/python3 -I - $RUN <<'PY'
import json, sys
a = json.load(open(sys.argv[1] + "/cor_unmodified/correct.json")); b = json.load(open(sys.argv[1] + "/cor_yours/correct.json"))
same = sum(x["ids"] == y["ids"] and all(abs((u or 0) - (w or 0)) <= 1e-3 for u, w in zip(x["lp"], y["lp"])) for x, y in zip(a, b))
print(f"correctness pass: {same}/{len(a)} outputs identical to the unmodified engine's; ended reasoning: unmodified "
      f"{sum(x['think_end'] for x in a)}, yours {sum(x['think_end'] for x in b)}")
PY
fi
