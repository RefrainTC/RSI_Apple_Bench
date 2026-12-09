# rtx4090-vllm-shared-prefix-serving: self-contained task image, built from public sources only.
#   Needs 1 NVIDIA GeForce RTX 4090 (24 GB, sm_89) to RUN; the anchor is calibrated on it. No GPU to BUILD.
#   Driver for CUDA >= 12.1 (R530 or newer) on the host. The CUDA libraries come with the PyTorch wheels.
#
# BUILD   (context = this package root; network needed: Ubuntu packages, uv, PyPI wheels, vLLM's per-commit wheel from
#          wheels.vllm.ai, the model from huggingface.co; ~22 GB image)
#     docker build [--build-arg UBUNTU_MIRROR=<mirror>] -f environment/Dockerfile -t phibench-ext/rtx4090-vllm-shared-prefix-serving:v1 .
#   No BuildKit features are used, so the classic builder and `docker buildx build --load` both work.
# RUN     docker run --rm --gpus all -it phibench-ext/rtx4090-vllm-shared-prefix-serving:v1
# SCORE   docker run --rm --gpus all --network=none --cpus=16 --memory=48g --shm-size=8g \
#           -v "$PWD/tests:/tests:ro" phibench-ext/rtx4090-vllm-shared-prefix-serving:v1 bash /tests/test.sh
#         -> /logs/verifier/reward.json
# RE-CALIBRATE on other hardware: see tests/ref_speedup.caveat.md.
#
# VERSION ANCHORS: CUDA 12.1 base (Ubuntu 22.04) · CPython 3.10.20 (uv 0.11.14) · torch 2.4.0 (PyPI, CUDA 12.1) ·
#   vLLM 0.5.5 per-commit wheel 029c71de11bc (2024-08) · vllm-flash-attn 2.6.1 · xformers 0.0.27.post2 ·
#   transformers 4.44.2 · RedHatAI/Meta-Llama-3-8B-Instruct-FP8 @ c5c6b5700a41. Every Python dependency is installed
#   from a hashed lock.
# The image never holds the reference solution: /app/repo is checked to be the unmodified starting code.
FROM nvidia/cuda:12.1.1-base-ubuntu22.04@sha256:457a4076c56025f51217bff647ca631c7880ad3dbf546b03728ba98297ebbc22

ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASK_BUDGET_SECS=14400

# UBUNTU_MIRROR (optional build arg): an Ubuntu archive mirror to use instead of archive/security.ubuntu.com
ARG UBUNTU_MIRROR=
RUN if [ -n "$UBUNTU_MIRROR" ]; then sed -i -e "s#http://archive.ubuntu.com/ubuntu#$UBUNTU_MIRROR#g" \
      -e "s#http://security.ubuntu.com/ubuntu#$UBUNTU_MIRROR#g" /etc/apt/sources.list; fi \
 && apt-get -o Acquire::Retries=5 update \
 && apt-get install -y --no-install-recommends git curl ca-certificates procps gcc libc6-dev file \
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
# trust_remote_code=True makes vLLM's worker create $HF_HOME/modules/__init__.py at start-up; create it here so a run
# writes nothing into the model tree (read-only under Apptainer, and part of the verifier's runtime digest)
RUN mkdir -p /app/hf/modules && touch /app/hf/modules/__init__.py

# No reference or wrong-edit patch in any layer, no /tests, and /app/repo is exactly the recorded starting code.
RUN set -eu; \
    hits="$(find / -xdev -type f \( -name 'oracle*.patch' -o -name 'negative*.patch' \) 2>/dev/null | head -5)"; \
    test -z "$hits"; \
    test ! -e /tests; \
    cd /app/repo; \
    test "$(git rev-list --count HEAD)" = "1"; \
    test -z "$(git status --porcelain)"; \
    find vllm -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | cmp - /opt/build/parent_installed_vllm.sha256; \
    echo "IMAGE_ASSERTS_OK"

ENV PATH=/app/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HF_HOME=/app/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1
WORKDIR /app/repo
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
