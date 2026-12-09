#!/usr/bin/env bash
# REVIEWER-ONLY ORACLE of the RTX 4090 variant: the strongest config-only launch measured on the RTX 4090. The strong
# baseline's own flags with a wider admission window (max-num-seqs 384) and async scheduling, started with `vllm serve`
# and 4 API server processes (--api-server-count only takes effect under `vllm serve`). It superseded the first anchor's
# launch (the same flags under the api_server entry point, best of a 21-variant flag sweep), which measured 3 % lower.
# Never baked into the image, never run at scoring.
set -euo pipefail
PORT="${PORT:-30001}"
MODEL_PATH="${MODEL_PATH:-/app/model}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
exec vllm serve "$MODEL_PATH" \
    --served-model-name default \
    --host 0.0.0.0 \
    --port "$PORT" \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.88 \
    --max-model-len 8192 \
    --max-num-seqs 384 \
    --max-num-batched-tokens 8192 \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --disable-log-requests \
    --trust-remote-code \
    --async-scheduling \
    --api-server-count 4
