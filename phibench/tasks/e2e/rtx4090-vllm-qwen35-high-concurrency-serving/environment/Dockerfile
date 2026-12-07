# rtx4090-vllm-qwen35-high-concurrency-serving: self-contained task image, built from public sources only.
#   Needs 1 NVIDIA GeForce RTX 4090 (24 GB, sm_89) to RUN; the anchor is calibrated on it. No GPU to BUILD.
#   Driver for CUDA >= 12.8 (R570 or newer) on the host.
#
# BUILD   (context = this package root; network needed: Ubuntu packages, uv, PyPI and PyTorch wheels, the model from
#          huggingface.co; ~35 GB image)
#     docker buildx build --load -f environment/Dockerfile -t phibench-ext/rtx4090-vllm-qwen35-high-concurrency-serving:v1 .
#   No BuildKit-only features are used, so the classic builder works too.
# RUN     docker run --rm --gpus all -it phibench-ext/rtx4090-vllm-qwen35-high-concurrency-serving:v1
# SCORE   docker run --rm --gpus all --network=none --cpus=16 --memory=64g --shm-size=8g \
#           -v "$PWD/tests:/tests:ro" phibench-ext/rtx4090-vllm-qwen35-high-concurrency-serving:v1 bash /tests/test.sh
#         -> /logs/verifier/reward.json
# RE-CALIBRATE on other hardware: see tests/ref_speedup.caveat.md.
#
# VERSION ANCHORS: CUDA 12.8.1 base · CPython 3.12.16 (uv 0.13.10) · vLLM 0.19.1 (PyPI) · torch 2.10.0+cu128 ·
#   triton 3.6.0 · transformers 5.9.0 · flashinfer-python 0.6.6 · Qwen/Qwen3.5-4B @ 851bf6e806ef. Every Python
#   package is installed from a hashed lock.
# The image never holds the reference solution or the scoring load: /opt/srv/pristine and /app/workspace are
# checked to be the unmodified starting point, and no compile cache is left in any layer.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66

ENV DEBIAN_FRONTEND=noninteractive TZ=UTC LANG=C.UTF-8 LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TASK_BUDGET_SECS=14400

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates procps libnuma1 util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /app/runtime /app/.timer /logs/verifier /logs/agent /logs/artifacts /opt/build /opt/srv
COPY environment/build/build.env environment/build/model_tools.lock environment/build/model.sha256 environment/build/fetch_model.sh /opt/build/
RUN bash /opt/build/fetch_model.sh
COPY environment/build/ /opt/build/
RUN bash /opt/build/build_env.sh

COPY environment/runtime/ /app/runtime/
COPY environment/workspace/WORKLOAD.md /app/WORKLOAD.md
COPY instruction.md /app/instruction.md
RUN cp /app/runtime/entrypoint.sh /app/entrypoint.sh \
 && cp /app/runtime/timer.sh /app/timer.sh \
 && cp /app/runtime/dev_bench.sh /app/dev_bench.sh \
 && chmod 0755 /app/entrypoint.sh /app/timer.sh /app/dev_bench.sh /app/runtime/*.sh \
 && rm -f /opt/build/deps.lock /opt/build/model_tools.lock

# No reference or wrong-edit patch in any layer, no /tests, no scoring load, no compile cache; the pristine tree and
# the workspace are exactly the recorded starting point.
RUN set -eu; \
    hits="$(find / -xdev -type f \( -name 'oracle*.patch' -o -name 'negative*.patch' -o -name 'hidden.json' -o -name 'corr_ref.json' -o -name 'corr_prompts.json' \) 2>/dev/null | head -5)"; \
    test -z "$hits" || { echo "reference or load file in the image: $hits"; exit 1; }; \
    test ! -e /tests; \
    caches="$(find /root /tmp /var/tmp /home /app /opt/srv -xdev \( -path /opt/srv/models -o -path /opt/srv/venv \) -prune -o \( -name '*.cubin' -o -name 'torchinductor_*' -o -name '.triton' -o -path '*/.cache/*' -o -name ComputeCache -o -path '*/.config/vllm*' \) -print 2>/dev/null | head -5)"; \
    test -z "$caches" || { echo "compile cache in the image: $caches"; exit 1; }; \
    cd /opt/srv/pristine && find . -type f | LC_ALL=C sort | xargs sha256sum | cmp - /opt/build/pristine.sha256; \
    cd /app/workspace && test "$(git rev-list --count HEAD)" = "1" && test -z "$(git status --porcelain)" \
      && find repo submission -type f | sed 's#^#./#' | LC_ALL=C sort | xargs sha256sum | cmp - /opt/build/pristine.sha256; \
    echo "IMAGE_ASSERTS_OK"

ENV PATH=/opt/srv/venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CUDA_HOME=/usr/local/cuda HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1
WORKDIR /app/workspace
ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["/bin/bash"]
