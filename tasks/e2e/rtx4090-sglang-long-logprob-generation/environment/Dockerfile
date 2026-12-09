# rtx4090-sglang-long-logprob-generation: self-contained task image, built from public sources only.
#   Needs 1 NVIDIA GeForce RTX 4090 (24 GB, sm_89) to RUN; the anchor is calibrated on it. No GPU to BUILD.
#   Driver for CUDA >= 12.8 (R570 or newer) on the host.
#
# BUILD   (context = this package root; network needed: Ubuntu packages, uv, PyPI wheels, the SGLang source tarball
#          from codeload.github.com, the model from huggingface.co; ~25 GB image)
#     docker build -f environment/Dockerfile -t phibench-ext/rtx4090-sglang-long-logprob-generation:v1 .
#   No BuildKit features are used, so the classic builder and `docker buildx build --load` both work.
# RUN     docker run --rm --gpus all -it phibench-ext/rtx4090-sglang-long-logprob-generation:v1
# SCORE   docker run --rm --gpus all --network=none --cpus=16 --memory=32g --shm-size=2g \
#           -v "$PWD/tests:/tests:ro" phibench-ext/rtx4090-sglang-long-logprob-generation:v1 bash /tests/test.sh
#         -> /logs/verifier/reward.json
# RE-CALIBRATE on other hardware: see tests/ref_speedup.caveat.md.
#
# VERSION ANCHORS: CUDA 12.8.1 (nvcc 12.8.93) · CPython 3.10.20 (uv 0.11.14) · torch 2.9.1+cu128 · triton 3.5.1 ·
#   sgl-kernel 0.3.20 · flashinfer 0.5.3 · transformers 4.57.1 · SGLang source at commit 075c5a5789e7 (2026-01) ·
#   Qwen/Qwen2.5-0.5B-Instruct @ 7ae557604adf. Every Python dependency is installed from a hashed lock.
# The image never holds the reference solution: /app/repo is checked to be the unmodified starting code.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66

ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASK_BUDGET_SECS=14400

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates procps libnuma1 \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /app/runtime /app/workspace /app/.timer /logs/verifier /logs/agent /logs/artifacts
COPY environment/runtime/mkfarm.sh /app/runtime/mkfarm.sh
COPY environment/build/ /opt/build/
RUN bash /opt/build/build_env.sh

COPY environment/runtime/ /app/runtime/
COPY environment/workspace/ /app/workspace/
COPY instruction.md /app/instruction.md
RUN cp /app/runtime/entrypoint.sh /app/entrypoint.sh \
 && cp /app/runtime/timer.sh /app/timer.sh \
 && cp /app/runtime/dev_bench.sh /app/dev_bench.sh \
 && chmod 0755 /app/entrypoint.sh /app/timer.sh /app/dev_bench.sh /app/runtime/*.sh

# No reference or wrong-edit patch in any layer, no /tests, and /app/repo is exactly the recorded starting code.
RUN set -eu; \
    hits="$(find / -xdev -type f \( -name 'oracle*.patch' -o -name 'negative*.patch' \) 2>/dev/null | head -5)"; \
    test -z "$hits"; \
    test ! -e /tests; \
    cd /app/repo; \
    test "$(git rev-list --count HEAD)" = "1"; \
    test -z "$(git status --porcelain)"; \
    find sglang -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - /opt/build/parent_installed_sgl.sha256; \
    echo "IMAGE_ASSERTS_OK"

ENV PATH=/app/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    SGLANG_DISABLE_CUDNN_CHECK=1
WORKDIR /app/repo
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
