#!/usr/bin/env bash
# dev_bench.sh : a DEV ESTIMATE of your workspace's serving throughput on this GPU (not the score).
#   bash /app/dev_bench.sh --wl 1024:64:128:256              your candidate, one run of that workload
#   bash /app/dev_bench.sh --wl 128:128:256:512 --paired      also the unmodified starting point, same prompts, ratios
# --wl IN:OUT:CONC:N = input tokens, output tokens, concurrency, number of prompts (repeatable). Prompts are random
# tokens from --seed (random by default). Results also go to /app/workspace/dev_runs/. See dev_bench.py.
exec /opt/srv/venv/bin/python -I /app/runtime/dev_bench.py "$@"
