#!/usr/bin/env bash
# REVIEWER-ONLY NEGATIVE of the RTX 4090 variant: the oracle launch plus fp8 weight quantization, a launch meant to be
# faster that changes greedy outputs, so the token-match gate must reject it (correctness_failed). Never baked, never run at
# scoring except to prove the gate.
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
    --api-server-count 4 \
    --quantization fp8
