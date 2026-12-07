#!/usr/bin/env bash
# dev_bench.sh [--pairs N] [--tree DIR] : time your working tree against the unmodified vLLM, for your own use.
#   Every run is a COLD START, as in scoring: a new Python process with new, empty compile caches (Triton, Inductor,
#   vLLM, CUDA JIT, FlashInfer, HOME, XDG), deleted afterwards. The job is a smaller version of the scored one with
#   other prompt seeds: LLM() with the scored engine settings, a first generate() of 4 prompts x 256 random token ids
#   -> 8 greedy tokens, then one more call of that shape. Runs alternate: unmodified, yours, yours, unmodified, ...
#   (--pairs N, default 1). Prints each run's cold time to first result (process launch -> first generate()
#   returned), its first-call time, the per-pair ratio (unmodified / yours) and whether the output token counts
#   match. It runs no correctness checks; the verifier's are described in /app/instruction.md. About 3-4 min per run.
#   The GPU must be otherwise idle.
#   --tree DIR  a vllm package directory to time instead of /app/repo/vllm
# Your tree is byte-compiled first (into its __pycache__ directories), as the verifier does for both trees.
# Run files: /tmp/dev_bench/r<n>/.
set -euo pipefail
PAIRS=1; TREE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --pairs) PAIRS=$2; shift;;
    --tree) TREE=$2; shift;;
    -h|--help) sed -n '2,13p' "$0"; exit 0;;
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
one() {  # one <tag> <venv>
  local out=$RUN/$1 C=$RUN/$1/cache; mkdir -p $out/home $out/tmp $out/cwd $C/{triton,th,inductor,vllm,xdg,nv,fi,torch}
  local t0; t0=$(date +%s.%N)
  ( cd $out/cwd && env -i HOME=$out/home TMPDIR=$out/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 PATH=$2/bin:/usr/bin:/bin \
    VIRTUAL_ENV=$2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 PYTHONDONTWRITEBYTECODE=1 \
    CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    VLLM_PORT=${DEV_PORT_BASE:-34100} MASTER_PORT=$(( ${DEV_PORT_BASE:-34100} + 50 )) \
    TRITON_CACHE_DIR=$C/triton TRITON_HOME=$C/th TORCHINDUCTOR_CACHE_DIR=$C/inductor VLLM_CACHE_ROOT=$C/vllm \
    VLLM_CONFIG_ROOT=$C/vllm/config XDG_CACHE_HOME=$C/xdg CUDA_CACHE_PATH=$C/nv FLASHINFER_WORKSPACE_BASE=$C/fi \
    TORCH_HOME=$C/torch HF_HOME=$C/xdg/hf \
    M=/app/model N=4 IN=256 OL=8 REPS=1 SEED_BASE=101 MEMU=0.85 LLM_KW='{"max_model_len": 4096, "max_num_seqs": 16}' \
    ${NVL:+LD_LIBRARY_PATH=$NVL TRITON_LIBCUDA_PATH=$NVL} \
    taskset -c "$CPUS" $2/bin/python3 -I /app/workspace/bench.py $out > $out/stdout.log 2>&1 ) \
    || { echo "run $1 failed; last lines of $out/stdout.log:"; tail -15 $out/stdout.log; rm -rf $C; exit 1; }
  echo "$t0" > $out/launch_stamp
  rm -rf $C
  $BASE/bin/python3 -I -c 'import json,sys; l=json.load(open(sys.argv[1]+"/latency.json")); t0=float(open(sys.argv[1]+"/launch_stamp").read()); print("  %s: cold time to first result %.1f s (LLM() %.1f s, first call %.2f s)" % (sys.argv[2], l["t_first_done"] - t0, l["startup_s"], l["first_s"]))' $out $1
}
echo "dev_bench: $PAIRS pair(s), unmodified vLLM vs $SRC (each run is a cold start)"
for i in $(seq 1 $PAIRS); do
  if [ $((i % 2)) = 1 ]; then one p${i}_unmodified $BASE; one p${i}_yours $MINE
  else one p${i}_yours $MINE; one p${i}_unmodified $BASE; fi
done
$BASE/bin/python3 -I - $RUN $PAIRS <<'PY'
import json, statistics, sys
run, n = sys.argv[1], int(sys.argv[2])
def cold(t):
    l = json.load(open(f"{run}/{t}/latency.json")); return l["t_first_done"] - float(open(f"{run}/{t}/launch_stamp").read()), l
r = []
for i in range(1, n + 1):
    (a, la), (b, lb) = cold(f"p{i}_unmodified"), cold(f"p{i}_yours"); r.append(a / b)
    same = la["out_tokens_per_rep"] == lb["out_tokens_per_rep"]
    print(f"pair {i}: unmodified {a:.1f} s, yours {b:.1f} s, ratio {r[-1]:.3f}, token counts {'equal' if same else 'DIFFER'}")
print(f"median ratio (unmodified / yours): {statistics.median(r):.3f}   run files: {run}")
PY
