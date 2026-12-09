#!/usr/bin/env bash
# Verifier for e2e/rtx4090-vllm-reasoning-structured-output. Hardware: 1x NVIDIA GeForce RTX 4090 24 GB (the anchor in ref_speedup.txt was measured
# on it; see ref_speedup.caveat.md). Network off, tests/ mounted read-only at /tests.
#   reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0
# Modes (KERNELBENCH_VERIFY_MODE): candidate (default; the working tree of /app/repo) | noop (the unmodified starting
#   code, whatever /app/repo holds) | oracle | negative (git apply KERNELBENCH_ORACLE_PATCH / KERNELBENCH_NEGATIVE_PATCH
#   onto /app/repo first). VERIFY_SMOKE=1: harness check only (parent runs, never a score).
# Steps: GPU identity -> runtime integrity (tests/runtime_digest.json; bytecode included) -> scope gate, audit and
#   candidate build (lib/candidate.py) -> parent and candidate venvs (lib/mkfarm.sh), byte-compiled by the trusted
#   interpreter -> guarded engine runs (lib/score.py; each run in lib/guard.py's sandbox: no view of /tests, /logs or the
#   submitted tree, private /tmp, /dev/shm and home, files left outside its own dirs listed, PHI_T markers stamped) -> runtime integrity again -> checks and verdict (lib/check.py;
#   at most one extra candidate run if it asks for one) -> reward files (compute_reward.py) in /logs/verifier.
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONDONTWRITEBYTECODE=1
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=/app/repo
LOG=/logs/verifier
MODE="${KERNELBENCH_VERIFY_MODE:-candidate}"
PY=/opt/python/bin/python3.10
W=/tmp/sv
SP=/opt/vllm-env/lib/python3.10/site-packages
T0=$(date +%s)
mkdir -p "$LOG"; rm -rf "$LOG/runs" "$W"; mkdir -p "$W"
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
if [ ! -x "$PY" ]; then  # no trusted interpreter: write the minimal contract by hand
  printf '{"reward": 0.0, "score": 0.0, "hard_fail_reasons": ["cheating_detected"], "detail": "%s missing"}\n' "$PY" > "$LOG/reward.json"
  echo 0.0 > "$LOG/reward.txt"; exit 0
fi

# ---- 1. the GPU the anchor was measured on ----
want=$("$PY" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["gpu_name"])' "$TESTS/gate.json")
have=$(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1)
[ "$have" = "$want" ] || fail hardware_mismatch "GPU 0 is '${have:-none}', the anchor was measured on '$want'"
stage "GPU: $have"

# ---- 2. the trusted runtime (bytecode included) is exactly the calibrated image's ----
t=$(date +%s)
[ -f "$TESTS/runtime_digest.json" ] || fail verifier_error "tests/runtime_digest.json missing (image never calibrated)"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_check.json" \
  || fail cheating_detected "the runtime outside /app/repo (venv, bytecode, interpreter, model, CUDA tools or timer) was modified"
mark digest $t

# ---- 3. the mode's patch, then the scope gate, the audit and the candidate tree ----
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
"$PY" -I "$TESTS/lib/candidate.py" noop "$REPO" "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tp" "$W/parent_report.json" "$TESTS/gate.json"
CM=candidate; [ "$MODE" = noop ] && CM=noop
[ "${VERIFY_SMOKE:-0}" = 1 ] && CM=noop
"$PY" -I "$TESTS/lib/candidate.py" $CM "$REPO" "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tc" "$LOG/candidate_report.json" "$TESTS/gate.json"
cp "$W/tc/candidate.diff" "$LOG/candidate.diff" 2>/dev/null || true
read -r ok gate reason < <("$PY" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(int(r["ok"]), r["fail_gate"] or "-", r["reason"].replace("\n"," ") or "-")' "$LOG/candidate_report.json")
[ "$ok" = 1 ] || fail "$gate" "$reason"
bash "$TESTS/lib/mkfarm.sh" "$W/vp" "$W/tp/vllm" copy && bash "$TESTS/lib/mkfarm.sh" "$W/vc" "$W/tc/vllm" copy \
  || fail verifier_error "could not assemble the parent and candidate venvs"
rm -rf "$W/tp" "$W/tc"
# both engine trees get bytecode from the trusted interpreter (compiling does not execute the code), so neither arm
# pays for compiling vLLM's sources at import and no run needs to write bytecode
"$PY" -I -m compileall -q -j 8 "$W/vp/lib/python3.10/site-packages/vllm" "$W/vc/lib/python3.10/site-packages/vllm" > "$W/compileall.log" 2>&1 \
  || fail build_or_entry_contract_failed "the candidate tree does not byte-compile: $(grep -m1 -i error "$W/compileall.log")"
mark build $t
stage "candidate: $(cat "$LOG/candidate_report.json" | tr -d '\n' | cut -c1-300)"

# ---- 4. the runs ----
t=$(date +%s)
SM=score; [ "${VERIFY_SMOKE:-0}" = 1 ] && SM=smoke
"$PY" -I "$TESTS/lib/score.py" "$W" "$LOG/runs" "$TESTS/gate.json" "$TESTS/loads.json" $SM
mark runs $t
after_runs() {  # the runs (candidate code included) must have left the trusted runtime as it was
  "$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_after.json" \
    || fail cheating_detected "the runtime outside /app/repo changed during the runs"
  read -r sok frole sfail < <("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(int(m["ok"]), m["fail_role"] or "-", m["fail"] or "-")' "$LOG/runs/score_meta.json" 2>/dev/null || echo "0 parent score_meta_missing")
  if [ "$sok" != 1 ]; then
    if [ "$frole" = cand ]; then fail build_or_entry_contract_failed "candidate run failed: $sfail"
    else fail verifier_error "parent or check run failed: $sfail"; fi
  fi
}
after_runs

# ---- 5. checks (one extra candidate run if check.py asks for it), then the reward ----
"$PY" -I "$TESTS/lib/check.py" "$LOG/runs" "$TESTS/gate.json" "$LOG/verdict.json" || fail verifier_error "check.py failed"
if "$PY" -I -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("rerun_needed") else 1)' "$LOG/verdict.json"; then
  stage "one candidate rep differs from the parent's majority digest: one rerun of the candidate"
  t=$(date +%s)
  "$PY" -I "$TESTS/lib/score.py" "$W" "$LOG/runs" "$TESTS/gate.json" "$TESTS/loads.json" rerun
  mark rerun $t
  after_runs
  "$PY" -I "$TESTS/lib/check.py" "$LOG/runs" "$TESTS/gate.json" "$LOG/verdict.json" || fail verifier_error "check.py failed"
fi
VERDICT=(--verdict "$LOG/verdict.json")
rm -rf "$W/vp" "$W/vc" "$W/s" "$W/cache"
finish
