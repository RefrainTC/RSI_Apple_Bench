#!/usr/bin/env bash
# dev_bench.sh : concurrent-burst dev benchmark of /app/submission/launch_server.sh (see dev_bench.py --help).
#   bash /app/dev_bench.sh --burst 128 --max-tokens 128 --long 0.25 --medium 0.25
exec python3 /app/dev_bench.py "$@"
