#!/usr/bin/env bash
# entrypoint.sh : start the harness-owned timer daemon (/app/timer.sh, Phi-Bench runtime contract), then run the
# given command. The model is baked at /opt/srv/models; the starting point is the one-commit git tree /app/workspace.
set -u
FRONTIER_TIMER_BOOTSTRAP=1 env -u BASH_ENV -u ENV /app/timer.sh >/dev/null 2>&1 &
if [ "$#" -gt 0 ]; then exec "$@"; fi
exec /bin/bash -l
