# rtx4090-sglang-lora-batch-decode: self-contained task image, built from public sources only.
#   Needs 1 NVIDIA GeForce RTX 4090 (24 GB, sm_89) to RUN; the anchor is calibrated on it. No GPU to BUILD.
#   Driver for CUDA >= 12.6 (R560 or newer) on the host. The CUDA libraries come with the PyTorch wheels.
#
# BUILD   (context = this package root; network needed: Ubuntu packages, uv, PyPI wheels, SGLang's source tarball from
#          codeload.github.com, the model from huggingface.co; ~20 GB image)
#     docker build [--build-arg UBUNTU_MIRROR=<mirror>] -f environment/Dockerfile -t phibench-ext/rtx4090-sglang-lora-batch-decode:v1 .
#   No BuildKit features are used, so the classic builder and `docker buildx build --load` both work.
# RUN     docker run --rm --gpus all -it phibench-ext/rtx4090-sglang-lora-batch-decode:v1
# SCORE   docker run --rm --gpus all --network=none --cpus=16 --memory=48g --shm-size=8g \
#           -v "$PWD/tests:/tests:ro" phibench-ext/rtx4090-sglang-lora-batch-decode:v1 bash /tests/test.sh
#         -> /logs/verifier/reward.json
# RE-CALIBRATE on other hardware: see tests/ref_speedup.caveat.md.
#
# VERSION ANCHORS: CUDA 12.6 base (Ubuntu 22.04) · CPython 3.10.20 (uv 0.11.14) · torch 2.7.1 (PyPI, CUDA 12.6) ·
#   sgl-kernel 0.1.7 · triton 3.3.1 · SGLang 0.4.7 at 777688b8929c (built from source, 2025-06) ·
#   Qwen/Qwen2.5-1.5B-Instruct @ 989aa7980e4c · two seeded random-weight rank-16 LoRA adapters. Every Python
#   dependency is installed from a hashed lock (flashinfer is not installed: the task uses the triton backends).
# The image never holds the reference solution: /app/repo is checked to be the unmodified starting code.
FROM nvidia/cuda:12.6.3-base-ubuntu22.04@sha256:a10f328daee4e6797838a34d5eab69618b907f6313f5e6370dc6ea0105ae9628

ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASK_BUDGET_SECS=14400

# UBUNTU_MIRROR (optional build arg): an Ubuntu archive mirror to use instead of archive/security.ubuntu.com
ARG UBUNTU_MIRROR=
RUN if [ -n "$UBUNTU_MIRROR" ]; then sed -i -e "s#http://archive.ubuntu.com/ubuntu#$UBUNTU_MIRROR#g" \
      -e "s#http://security.ubuntu.com/ubuntu#$UBUNTU_MIRROR#g" /etc/apt/sources.list; fi \
 && apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends git curl ca-certificates procps gcc libc6-dev file libnuma1 \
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

ENV PATH=/app/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HOME=/app/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 SGLANG_DISABLE_USAGE_STATS=1
WORKDIR /app/repo
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
