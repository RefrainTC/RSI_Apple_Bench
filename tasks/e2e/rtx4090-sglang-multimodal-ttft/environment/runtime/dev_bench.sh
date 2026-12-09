#!/usr/bin/env bash
# dev_bench.sh [--rounds N] [--seed K] [--workloads LIST] [--no-warmup] : time your working tree against the unmodified
# tree, for your own use. Runs the task's own benchmark, /app/workspace/public/run_benchmark.py --with-baseline: one
# discarded warm-up server per tree (unless --no-warmup), then N rounds (default 2) that alternate the two trees, one
# server per tree per round driven over the workload points with public/_mm_ttft_client.py (the client the scored run
# uses). It prints each point's mean TTFT per tree, the ratios (unmodified / yours), their geometric mean over the
# scored points and the guard readings. It runs no output checks; the verifier's are described in /app/instruction.md.
#   --seed K       the seed every image and prompt is drawn from (default 101; the scored seed is not in this container)
#   --workloads L  all (default), anchor, or a comma-separated list of point names from public/workloads.json
# The unmodified tree is staged from /app/repo's own starting commit (tag inference_base). The GPU must be otherwise
# idle. A full call takes about 15 minutes. Run files: /tmp/dev_bench/r<n>/.
set -euo pipefail
ROUNDS=2; SEED=101; WL=all; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --rounds) ROUNDS=$2; shift;;
    --seed) SEED=$2; shift;;
    --workloads) WL=$2; shift;;
    --no-warmup) EXTRA+=(--no-warmup);;
    -h|--help) sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown argument $1"; exit 2;;
  esac; shift
done
ROOT=/tmp/dev_bench; mkdir -p $ROOT
N=$(ls $ROOT | grep -c '^r[0-9]' || true); RUN=$ROOT/r$((N + 1)); mkdir -p $RUN/ws $RUN/home $RUN/tmp
ln -s /app/repo $RUN/ws/repo; ln -s /app/model $RUN/ws/model; ln -s /app/workspace/public $RUN/ws/public
NVL=""; [ -d /.singularity.d/libs ] && NVL=/.singularity.d/libs   # Apptainer --nv binds the host driver here
cd $RUN && env -i HOME=$RUN/home TMPDIR=$RUN/tmp USER=root LANG=C.UTF-8 LC_ALL=C.UTF-8 TERM=dumb \
  PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/bin:/bin VIRTUAL_ENV=/opt/venv CUDA_HOME=/usr/local/cuda \
  TORCH_CUDA_ARCH_LIST=8.9 CUDA_VISIBLE_DEVICES=0 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
  INFB_WORKSPACE=$RUN/ws INFB_VLLM_PYTHON=/opt/venv/bin/python3 INFB_VENV=/opt/venv INFB_MODEL_PATH=/app/model \
  INFB_BENCH_SEED=$SEED INFB_EXTRA_SERVE_ARGS="${INFB_EXTRA_SERVE_ARGS:-}" ${NVL:+LD_LIBRARY_PATH=$NVL} \
  /opt/venv/bin/python3 -I /app/workspace/public/run_benchmark.py --with-baseline --rounds $ROUNDS --workloads $WL \
    --port ${DEV_PORT_BASE:-34100} "${EXTRA[@]+"${EXTRA[@]}"}" 2>&1 | tee $RUN/dev_bench.log
echo "run files: $RUN"
