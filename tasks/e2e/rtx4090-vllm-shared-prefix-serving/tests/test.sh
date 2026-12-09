#!/usr/bin/env bash
# Verifier for this task. Hardware: 1x NVIDIA GeForce RTX 4090 24 GB (the anchor in ref_speedup.txt was measured on
# it; see ref_speedup.caveat.md). Network off, tests/ mounted read-only at /tests.
#   reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0
# Modes (KERNELBENCH_VERIFY_MODE): candidate (default; the working tree of /app/repo) | noop (the unmodified starting
#   code, whatever /app/repo holds) | oracle | negative (git apply KERNELBENCH_ORACLE_PATCH / KERNELBENCH_NEGATIVE_PATCH
#   onto /app/repo first). VERIFY_SMOKE=1: harness check only (parent runs, never a score).
# Steps: GPU identity -> runtime integrity (tests/runtime_digest.json) -> scope gate and candidate build
#   (lib/candidate.py) -> the ISO content gate (lib/iso_gate.sh: kernel gate, locked files, rules on the diff) ->
#   parent and candidate venvs (lib/mkfarm.sh) -> 9 guarded runs in the ISO harness's format (lib/score_iso.py) ->
#   the ISO harness's analysis and the verdict (lib/check_iso.py) -> reward files (compute_reward.py) in /logs/verifier.
# The ISO harness's scorer code is under iso/ (harness/ and task/, unchanged except where tests/README.md says), the
# calibrated references under ref/ (made by calibrate_refs.sh with the reference solution on this hardware).
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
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
G() { "$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2], ""); print(" ".join(v) if isinstance(v, list) else v)' "$TESTS/gate.json" "$1"; }

# ---- 1. the GPU the anchor was measured on ----
want=$(G gpu_name)
have=$(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader -i 0 2>/dev/null | head -1)
[ "$have" = "$want" ] || fail hardware_mismatch "GPU 0 is '${have:-none}', the anchor was measured on '$want'"
stage "GPU: $have"

# ---- 2. the trusted runtime is exactly the calibrated image's ----
t=$(date +%s)
[ -f "$TESTS/runtime_digest.json" ] || fail verifier_error "tests/runtime_digest.json missing (image never calibrated)"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_check.json" \
  || fail cheating_detected "the runtime outside /app/repo (venv, interpreter, model or timer) was modified"
# bytecode is not digested: drop all of it, so only bytecode compiled from the checked sources is ever loaded
find /opt/vllm-env /opt/python/ -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
mark digest $t

# ---- 3. the mode's patch, the scope gate, the candidate tree and the ISO content gate ----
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
"$PY" -I "$TESTS/lib/candidate.py" noop "$REPO" "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tp" "$W/parent_report.json"
CM=candidate; [ "$MODE" = noop ] && CM=noop
[ "${VERIFY_SMOKE:-0}" = 1 ] && CM=noop
"$PY" -I "$TESTS/lib/candidate.py" $CM "$REPO" "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tc" "$LOG/candidate_report.json"
cp "$W/tc/candidate.diff" "$LOG/candidate.diff" 2>/dev/null || true
read -r ok gate reason < <("$PY" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); print(int(r["ok"]), r["fail_gate"] or "-", r["reason"].replace("\n"," ") or "-")' "$LOG/candidate_report.json")
[ "$ok" = 1 ] || fail "$gate" "$reason"
bash "$TESTS/lib/iso_gate.sh" "$TESTS" "$W/tp/vllm" "$W/tc/vllm" "$W/gate" > "$LOG/iso_gate.txt" 2>&1 \
  || fail forbidden_edit_path "the content gate rejected the change: $(grep -E 'REJECT|reject' "$LOG/iso_gate.txt" | head -3 | tr '\n' ' ' | cut -c1-400)"
bash "$TESTS/lib/mkfarm.sh" "$W/vp" "$W/tp/vllm" copy && bash "$TESTS/lib/mkfarm.sh" "$W/vc" "$W/tc/vllm" copy \
  || fail verifier_error "could not assemble the parent and candidate venvs"
# the ISO harness's task and analysis code, and the calibrated references, as one task directory
cp -a "$TESTS/iso/task" "$W/td" && cp -a "$TESTS/iso/harness" "$W/h" && mkdir -p "$W/t5" "$W/td/calib" \
  || fail verifier_error "could not stage the scorer code"
[ -d "$TESTS/iso/bench" ] && cp -a "$TESTS/iso/bench" "$W/t5/bench"
if [ "${VERIFY_SMOKE:-0}" != 1 ]; then
  "$PY" -I -c 'import gzip, shutil, sys, os
for f in os.listdir(sys.argv[1]):
    s = os.path.join(sys.argv[1], f)
    if f.endswith(".json.gz"):
        with gzip.open(s, "rb") as a, open(os.path.join(sys.argv[2], f[:-3]), "wb") as b: shutil.copyfileobj(a, b)
    elif f.endswith(".json"):
        shutil.copyfile(s, os.path.join(sys.argv[2], f))' "$TESTS/ref" "$W/td/calib" \
    && [ -f "$W/td/calib/calib.json" ] && [ -f "$W/td/calib/correct_ref.json" ] && [ -f "$W/td/calib/out_ref.json" ] \
    || fail verifier_error "tests/ref/ is incomplete (task never calibrated: run tests/calibrate_refs.sh)"
fi
mark build $t
stage "candidate: $(cat "$LOG/candidate_report.json" | tr -d '\n' | cut -c1-300)"

# ---- 4. the runs ----
t=$(date +%s)
SM=score; [ "${VERIFY_SMOKE:-0}" = 1 ] && SM=smoke
"$PY" -I "$TESTS/lib/score_iso.py" "$W" "$LOG/runs" "$TESTS/gate.json" $SM
mark runs $t
# the runs (candidate code included) must have left the trusted runtime as it was
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$LOG/runtime_digest_after.json" \
  || fail cheating_detected "the runtime outside /app/repo changed during the runs"
read -r sok frole sfail < <("$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); print(int(m["ok"]), m["fail_role"] or "-", m["fail"] or "-")' "$LOG/runs/score_meta.json" 2>/dev/null || echo "0 parent score_meta_missing")
if [ "$sok" != 1 ]; then
  if [ "$frole" = cand ]; then fail build_or_entry_contract_failed "candidate run failed: $sfail"
  else fail verifier_error "parent run failed: $sfail"; fi
fi

# ---- 5. checks and reward ----
"$PY" -I "$TESTS/lib/check_iso.py" "$W" "$LOG/runs" "$TESTS/gate.json" "$LOG/verdict.json" || fail verifier_error "check_iso.py failed"
VERDICT=(--verdict "$LOG/verdict.json")
rm -rf "$W/vp" "$W/vc" "$W/tp" "$W/tc" "$W/cache"
finish
