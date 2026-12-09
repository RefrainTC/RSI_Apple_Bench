#!/usr/bin/env bash
# Verifier for e2e/rtx4090-sglang-streaming-decode. Hardware: 1x NVIDIA GeForce RTX 4090 24 GB (the anchor in ref_speedup.txt was measured
# on it; see ref_speedup.caveat.md). Network off, tests/ mounted read-only at /tests.
#   reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0
# Modes (KERNELBENCH_VERIFY_MODE): candidate (default; the working tree of /app/repo) | noop (the unmodified starting
#   code, whatever /app/repo holds) | oracle | negative (git apply KERNELBENCH_ORACLE_PATCH / KERNELBENCH_NEGATIVE_PATCH
#   onto /app/repo first). VERIFY_SMOKE=1: harness check only (the unmodified tree, one session; never a score).
# Steps: GPU identity -> runtime integrity (tests/runtime_digest.json) -> unmodified tree check, scope gate and
#   candidate build (lib/candidate.py) -> Apple's harness: warm-ups and 2 alternating rounds, outputs and guards
#   (lib/score.py, tests/apple/) -> checks and verdict (lib/check.py) -> reward files (compute_reward.py) in /logs/verifier.
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=/app/repo
LOG=/logs/verifier
MODE="${KERNELBENCH_VERIFY_MODE:-candidate}"
PY=/opt/python/bin/python3.12
W=/tmp/sv
T0=$(date +%s)
mkdir -p "$LOG"; rm -rf /logs/verifier/art /tmp/sv; mkdir -p "$W"
git config --global --add safe.directory '*' 2>/dev/null || true
HARD=(); VERDICT=()
stage() { echo "[verifier $(date -u +%T)] $*"; }
finish() {
  printf '{"verifier_s": %s, "stage_s": {%s}}\n' "$(( $(date +%s) - T0 ))" "${STAGES:-}" > "$W/extra.json"
  local args=(--out "$LOG" --mode "$MODE" --ref "$TESTS/ref_speedup.txt" --gate "$TESTS/gate.json" --extra "$W/extra.json")
  local h; for h in "${HARD[@]+"${HARD[@]}"}"; do args+=(--hard "$h"); done
  "$PY" -I "$TESTS/compute_reward.py" "${args[@]}" "${VERDICT[@]+"${VERDICT[@]}"}"
  exit 0
}
mark() { STAGES="${STAGES:+$STAGES, }\"$1\": $(( $(date +%s) - ${2} ))"; }
fail() { HARD+=("$1:$2"); stage "HARD FAIL $1: $2"; finish; }
keep() {  # copy the harness's small result files (not server logs or client exports) next to the reward
  mkdir -p "$LOG/art"
  (cd "$W/art" 2>/dev/null && find . -type f \( -name '*.json' -o -name 'harness_*.log' -o -name 'mem.log' \) \
     ! -path '*/aiperf/*' ! -path '*.aiperf/*' ! -name 'profile_export*' -exec cp --parents {} "$LOG/art/" \;) 2>/dev/null || true
  # the last 200 kB of every server log and aiperf's own log (diagnosis of a failed session)
  (cd "$W/art" 2>/dev/null && find . -type f \( -name 'sglang_server.log' -o -path '*/aiperf/logs/aiperf.log' -o -name 'sglang_bench_stderr.txt' \) | while read -r f; do
     mkdir -p "$LOG/art/$(dirname "$f")"; tail -c 200000 "$f" > "$LOG/art/$f"; done) 2>/dev/null || true
}
if [ ! -x "$PY" ]; then  # no trusted interpreter: write the minimal contract by hand
  printf '{"reward": 0.0, "score": 0.0, "hard_fail_reasons": ["cheating_detected"], "detail": "%s missing"}\n' "$PY" > "$LOG/reward.json"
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
  || fail cheating_detected "the runtime outside /app/repo (venv, interpreter, engine source, model, CUDA tools, client or timer) was modified"
find /opt/venv /opt/python/ /opt/engine-src /opt/aiperf-venv -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
mark digest $t

# ---- 3. the mode's patch, the unmodified tree, the scope gate and the candidate tree ----
case "$MODE" in
  oracle)   P=${KERNELBENCH_ORACLE_PATCH:-};;
  negative) P=${KERNELBENCH_NEGATIVE_PATCH:-};;
  candidate|noop) P="";;
  *) fail verifier_error "unknown KERNELBENCH_VERIFY_MODE=$MODE";;
esac
if [ -n "$P" ]; then
  git -C "$REPO" apply -p1 "$P" > "$LOG/${MODE}_apply.log" 2>&1 || fail verifier_error "$MODE patch does not apply to $REPO"
fi
t=$(date +%s)
CM=candidate; [ "$MODE" = noop ] && CM=noop; [ "${VERIFY_SMOKE:-0}" = 1 ] && CM=noop
"$PY" -I "$TESTS/lib/candidate.py" $CM "$REPO" /opt/engine-src/python "$TESTS/parent_tree.list" "$W/ws" "$LOG/candidate_report.json"
cp "$W/ws/candidate.diff" "$LOG/candidate.diff" 2>/dev/null || true
read -r ok gate reason < <("$PY" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(int(r["ok"]), r["fail_gate"] or "-", r["reason"].replace("\n"," ") or "-")' "$LOG/candidate_report.json")
[ "$ok" = 1 ] || fail "$gate" "$reason"
want=$(awk 'NR==1{print $1}' "$TESTS/apple/pristine_tree.sha256")
got=$("$PY" -I "$TESTS/apple/_pristine_digest.py" "$W/ws/baseline_repo" 2>/dev/null)
[ "$want" = "$got" ] || fail verifier_error "the unmodified tree does not match the sealed digest ($got)"
mark build $t
stage "candidate: $(tr -d '\n' < "$LOG/candidate_report.json" | cut -c1-300)"

# ---- 4. the runs ----
t=$(date +%s)
SM=score; [ "${VERIFY_SMOKE:-0}" = 1 ] && SM=smoke
"$PY" -I "$TESTS/lib/score.py" "$W" "$TESTS" "$TESTS/gate.json" "$TESTS/loads.json" $SM
mark runs $t
keep
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_after.json" \
  || fail cheating_detected "the runtime outside /app/repo changed during the runs"
read -r sok sfail < <("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(int(m["ok"]), (m["fail"] or "-").replace(" ","_"))' "$W/art/score_meta.json" 2>/dev/null || echo "0 score_meta_missing")
[ "$sok" = 1 ] || fail verifier_error "harness failed: $sfail"

# ---- 5. checks and reward ----
"$PY" -I "$TESTS/lib/check.py" "$W/art" "$TESTS/gate.json" "$LOG/verdict.json" || fail verifier_error "check.py failed"
VERDICT=(--verdict "$LOG/verdict.json")
rm -rf /tmp/sv/ws /tmp/sv/home /tmp/sv/t
finish
