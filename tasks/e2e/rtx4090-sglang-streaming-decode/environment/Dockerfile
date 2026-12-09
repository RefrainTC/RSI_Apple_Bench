# rtx4090-sglang-streaming-decode: self-contained task image, built from public sources only.
#   Needs 1 NVIDIA GeForce RTX 4090 (24 GB, sm_89) to RUN; the anchor is calibrated on it. No GPU to BUILD.
#   Driver for CUDA >= 12.8 (R570 or newer) on the host.
#
# BUILD   (context = this package root; network needed: Ubuntu packages, uv, PyPI and two public wheel indexes, the
#          SGLang source tarball from codeload.github.com, the model from huggingface.co; ~25 GB image)
#     docker build -f environment/Dockerfile -t phibench-ext/rtx4090-sglang-streaming-decode:v1 .
#   No BuildKit features are used, so the classic builder and `docker buildx build --load` both work.
# RUN     docker run --rm --gpus all -it phibench-ext/rtx4090-sglang-streaming-decode:v1
# SCORE   docker run --rm --gpus all --network=none --cpus=16 --memory=60g --shm-size=8g \
#           -v "$PWD/tests:/tests:ro" phibench-ext/rtx4090-sglang-streaming-decode:v1 bash /tests/test.sh
#         -> /logs/verifier/reward.json
# RE-CALIBRATE on other hardware: see tests/ref_speedup.caveat.md.
#
# VERSION ANCHORS: CUDA 12.8.1 · CPython 3.12.13 (uv 0.11.14) · torch 2.11.0+cu128 · triton 3.6.0 ·
#   sglang-kernel 0.4.2.post2+cu129 · flashinfer 0.6.11.post1 · transformers 5.6.0 · SGLang source (python/) at commit 163b97012707 ·
#   Qwen/Qwen2.5-1.5B-Instruct @ 989aa7980e4c. Every Python dependency is installed from a hashed lock.
# The image never holds the reference solution: /app/repo is checked to be the unmodified starting code.
# Some files under /app/workspace/public are derived from Apple sample code (see the LICENSE file there).
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66

ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASK_BUDGET_SECS=14400

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates procps libnuma1 build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY environment/base/ /opt/base/
RUN bash /opt/base/build_base.sh

RUN mkdir -p /app/runtime /app/workspace /app/.timer /logs/verifier /logs/agent /logs/artifacts
COPY environment/build/ /opt/build/
RUN bash /opt/build/build_task.sh

COPY environment/runtime/ /app/runtime/
COPY environment/workspace/ /app/workspace/
COPY instruction.md /app/instruction.md
RUN cp /app/runtime/entrypoint.sh /app/entrypoint.sh \
 && cp /app/runtime/timer.sh /app/timer.sh \
 && cp /app/runtime/dev_bench.sh /app/dev_bench.sh \
 && ln -s /app/repo /app/workspace/repo && ln -s /app/model /app/workspace/model \
 && chmod 0755 /app/entrypoint.sh /app/timer.sh /app/dev_bench.sh /app/runtime/*.sh

# No reference or wrong-edit patch in any layer, no /tests, and /app/repo is exactly the recorded starting code.
RUN set -eu; \
    hits="$(find / -xdev -type f \( -name 'oracle*.patch' -o -name 'negative*.patch' \) 2>/dev/null | head -5)"; \
    test -z "$hits"; \
    test ! -e /tests; \
    cd /app/repo; \
    test "$(git rev-list --count HEAD)" = "1"; \
    test -z "$(git status --porcelain)"; \
    { find . -path ./.git -prune -o -type f ! -name .gitignore -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sed 's#  \./#  python/#; s/^/f /'; \
      find . -path ./.git -prune -o -type l -print | LC_ALL=C sort | while read -r l; do echo "l $(readlink "$l")  python/${l#./}"; done; } \
      | cmp - /opt/build/engine_src.list; \
    echo "IMAGE_ASSERTS_OK"

ENV PATH=/opt/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    VIRTUAL_ENV=/opt/venv CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
    INFB_WORKSPACE=/app/workspace INFB_VLLM_PYTHON=/opt/venv/bin/python3 INFB_VENV=/opt/venv INFB_MODEL_PATH=/app/model \
    INFB_AIPERF_BIN=/opt/aiperf-venv/bin/aiperf INFB_EXTRA_SERVE_ARGS="--mem-fraction-static 0.80"
WORKDIR /app/repo
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
