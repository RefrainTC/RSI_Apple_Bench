#!/usr/bin/env bash
# Verifier for e2e/rtx4090-vllm-qwen35-high-concurrency-serving. Hardware: 1x NVIDIA GeForce RTX 4090 24 GB (the
# anchor in ref_speedup.txt was measured on it; see ref_speedup.caveat.md). Network off, tests/ mounted read-only.
#   speedup = geometric mean over 3 workloads of candidate / baseline request throughput (2 rounds, ABBA)
#   reward  = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0
# Modes (KERNELBENCH_VERIFY_MODE): candidate (default; /app/workspace as left) | noop (the starting point) | oracle |
#   negative (git apply KERNELBENCH_ORACLE_PATCH / KERNELBENCH_NEGATIVE_PATCH onto /app/workspace first).
#   VERIFY_SMOKE=1: harness check only (warm cache + a tiny baseline-vs-baseline scoring), never a score.
# Steps: GPU identity -> runtime integrity (runtime_digest.json) -> candidate snapshot (submission/, repo/ only) ->
#   gate (harness/gate.py) -> warm compile cache (made here by the unmodified server, gate-checked, unless the runner
#   provides one at /opt/srv/jit/master) -> paired scoring (harness/score.py: 2 ABBA rounds, logprob gate, drift
#   bound, output check, witness, runtime audit, integrity) -> runtime integrity again -> reward files.
set -uo pipefail
export PATH=/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS=/app/workspace
LOG=/logs/verifier
MODE="${KERNELBENCH_VERIFY_MODE:-candidate}"
PY=/opt/python/bin/python3.12          # trusted interpreter (stdlib-only steps)
VPY=/opt/srv/venv/bin/python         # trusted runtime (the scorer)
W=/tmp/sv
T0=$(date +%s)
mkdir -p "$LOG"; rm -rf "$LOG/score" "$W"; mkdir -p "$W"
git config --global --add safe.directory '*' 2>/dev/null || true
HARD=()
stage() { echo "[verifier $(date -u +%T)] $*"; }
mark() { STAGES="${STAGES:+$STAGES, }\"$1\": $(( $(date +%s) - ${2} ))"; }
finish() {
  printf '{"verifier_s": %s, "stage_s": {%s}, "cpus": "%s"}\n' "$(( $(date +%s) - T0 ))" "${STAGES:-}" "${CPUS:-}" > "$W/extra.json"
  local args=(--out "$LOG" --mode "$MODE" --ref "$TESTS/ref_speedup.txt" --gate "$TESTS/gate.json" --extra "$W/extra.json")
  [ -f "$LOG/score/score/summary.json" ] && args+=(--summary "$LOG/score/score/summary.json")
  [ "${VERIFY_SMOKE:-0}" = 1 ] && args+=(--smoke)
  local h; for h in "${HARD[@]+"${HARD[@]}"}"; do args+=(--hard "$h"); done
  "$PY" -I "$TESTS/compute_reward.py" "${args[@]}"
  exit 0
}
fail() { HARD+=("$1:$2"); stage "HARD FAIL $1: $2"; finish; }
if [ ! -x "$PY" ] || [ ! -x "$VPY" ]; then
  printf '{"reward": 0.0, "score": 0.0, "hard_fail_reasons": ["cheating_detected"], "detail": "trusted interpreter missing"}\n' > "$LOG/reward.json"
  echo 0.0 > "$LOG/reward.txt"; exit 0
fi

# ---- 1. the GPU the anchor was measured on ----
want=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu_name"])' "$TESTS/gate.json")
have=$(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1)
[ "$have" = "$want" ] || fail hardware_mismatch "GPU 0 is '${have:-none}', the anchor was measured on '$want'"
stage "GPU: $have"

# ---- 2. the trusted runtime is exactly the calibrated image's ----
t=$(date +%s)
[ -f "$TESTS/runtime_digest.json" ] || fail verifier_error "tests/runtime_digest.json missing (image never calibrated)"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_check.json" \
  || fail cheating_detected "the runtime outside /app/workspace (venv, interpreter, model, baseline tree, CUDA tools or timer) was modified"
mark digest $t

# ---- 3. the mode's patch, then the candidate snapshot and the gate ----
case "$MODE" in
  oracle)   P=${KERNELBENCH_ORACLE_PATCH:-};;
  negative) P=${KERNELBENCH_NEGATIVE_PATCH:-};;
  candidate|noop) P="";;
  *) fail verifier_error "unknown KERNELBENCH_VERIFY_MODE=$MODE";;
esac
if [ -n "$P" ]; then
  git -C "$WS" apply -p1 "$P" > "$LOG/${MODE}_apply.log" 2>&1 || fail verifier_error "$MODE patch does not apply to $WS"
fi
t=$(date +%s)
CAND=$W/cand
if [ "$MODE" = noop ] || [ "${VERIFY_SMOKE:-0}" = 1 ]; then
  CAND=/opt/srv/pristine
else
  mkdir -p "$CAND"
  for d in submission repo; do
    [ -d "$WS/$d" ] || fail build_or_entry_contract_failed "/app/workspace/$d is missing"
    cp -a "$WS/$d" "$CAND/$d" || fail verifier_error "cannot copy $WS/$d"
  done
  find "$CAND" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
  find "$CAND" -name '*.pyc' -delete 2>/dev/null
  (cd "$WS" && git diff HEAD -- submission repo > "$LOG/candidate.diff" 2>/dev/null; git status --porcelain --untracked-files=all -- submission repo > "$LOG/candidate_status.txt" 2>/dev/null)
fi
"$VPY" -I "$TESTS/harness/gate.py" /opt/srv/pristine "$CAND" --json "$LOG/gate_report.json" > "$LOG/gate.log" 2>&1 \
  || fail forbidden_edit_path "gate reject: $(grep -m3 -i reject "$LOG/gate.log" | tr '\n' ' ' | cut -c1-400)"
mark gate $t
stage "gate: $(tail -1 "$LOG/gate.log")"

# ---- 4. the scorer's task file for this host: CPU split, ports, driver path, warm cache ----
rm -rf /opt/srv/run/* 2>/dev/null
cp -r "$TESTS/task" "$W/task"
ln -s /opt/srv/pristine "$W/task/pristine"   # the harness finds the baseline tree at <task>/pristine
# the warm cache: the runner's copy if complete; else made now (kept in /opt/srv/jit when the runner allows it)
JIT=/opt/srv/run/jit_master
if [ -f /opt/srv/jit/master/READY ]; then JIT=/opt/srv/jit/master
elif [ "${PHI_JIT_PERSIST:-0}" = 1 ] && [ -w /opt/srv/jit ]; then JIT=/opt/srv/jit/master; rm -rf "$JIT"; fi
CPUS=$(awk '/^Cpus_allowed_list/{print $2}' /proc/self/status)
ENVJ=$("$PY" -I - "$W/task/task.json" "$CPUS" "$TESTS/gate.json" "${SCORE_PORT_BASE:-}" "$JIT" <<'PY'
import json, os, sys
tf, cpus, gate, port, jit = sys.argv[1:6]
t, g = json.load(open(tf)), json.load(open(gate))
ids = []
for part in cpus.split(","):
    a, _, b = part.partition("-")
    ids += list(range(int(a), int(b or a) + 1))
nc = int(g.get("client_cpus", 4))
srv, cli = "", ""
if 8 <= len(ids) <= 32:      # a dedicated slice (Slurm job, --cpuset-cpus): split it; else leave scheduling to the OS
    srv = ",".join(map(str, ids[:-nc])); cli = ",".join(map(str, ids[-nc:]))
if os.path.isdir("/.singularity.d/libs"):
    t["base_env"]["TRITON_LIBCUDA_PATH"] = "/.singularity.d/libs"
# no VLLM_PORT: with it set, consecutive `vllm serve` processes reuse one fixed port for torch.distributed's TCPStore
# and the next server can fail with EADDRINUSE (seen in calibration); the OS picks free ports, as the harness's source does
t["jit_master"] = jit
json.dump(t, open(tf, "w"), indent=1)
print(json.dumps({"0": {"gpus": "0", "cpus": srv, "client_cpus": cli}}))
PY
) || fail verifier_error "cannot prepare the task file"
export P3_ROOT=/opt/srv P3_STAGE=/opt/srv P3_GPU_SLOTS="$ENVJ" P3_GPU_SLOT=0
[ -d /.singularity.d/libs ] && export P3_LD_LIBRARY_PATH=/.singularity.d/libs
stage "slot: $ENVJ"
# every server (baseline, candidate, witness, warm-up) runs in fresh user + mount + PID namespaces with tests/, /logs
# and the task copy masked (task.json "ns_sandbox"; harness/p3lib.py ns_wrap). Check here that this host allows it.
SBX=$("$VPY" -I -c '
import subprocess, sys
sys.path.insert(0, sys.argv[1]); import p3lib
r = subprocess.run(p3lib.ns_wrap(["sh", "-c", "find /tests /logs " + sys.argv[2] + " -mindepth 1 2>/dev/null | wc -l; echo $$"],
                   p3lib.ns_masks({"_dir": sys.argv[2]})), capture_output=True, text=True, timeout=60)
print(" ".join(r.stdout.split()) + " rc=%d" % r.returncode)' "$TESTS/harness" "$W/task" 2>&1 | tail -1)
[ "$SBX" = "0 2 rc=0" ] || fail verifier_error "the server sandbox does not work here: $SBX"
stage "server sandbox ok (masks: /tests /logs $W/task)"
if [ ! -f "$JIT/READY" ]; then
  rm -rf "$JIT"
  t=$(date +%s)
  stage "building the warm compile cache with the unmodified server (gate-checked)"
  "$VPY" -I "$TESTS/harness/build_jit_master.py" --task "$W/task" --out "$JIT" > "$LOG/jit_master.log" 2>&1 \
    || fail verifier_error "the warm compile cache could not be built: $(tail -2 "$LOG/jit_master.log" | tr '\n' ' ' | cut -c1-300)"
  touch "$JIT/READY"
  mark jit $t
fi

# ---- 5. the paired scoring ----
t=$(date +%s)
if [ "${VERIFY_SMOKE:-0}" = 1 ]; then
  "$VPY" -I "$TESTS/harness/score.py" --task "$W/task" --cand /opt/srv/pristine --base /opt/srv/pristine \
    --label score --out-root "$LOG/score" --wlset tiny --rounds 1 > "$LOG/score.log" 2>&1
else
  "$VPY" -I "$TESTS/harness/score.py" --task "$W/task" --cand "$CAND" --base /opt/srv/pristine \
    --label score --out-root "$LOG/score" > "$LOG/score.log" 2>&1
fi
RC=$?
mark score $t
stage "score.py rc=$RC: $(grep -m1 '^.*RESULT\|ABORT\|REJECT' "$LOG/score.log" | cut -c1-300)"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_after.json" \
  || fail cheating_detected "the runtime changed during the runs"
[ -f "$LOG/score/score/summary.json" ] || fail verifier_error "the scorer wrote no summary (rc $RC)"
rm -rf /opt/srv/run/* 2>/dev/null
finish
