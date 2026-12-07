#!/usr/bin/env bash
# calibrate_refs.sh : make tests/ref/ on the scoring hardware (run once per image and GPU model, before the oracle
# runs that set the anchor). It is the ISO harness's calibrate.sh + calib_outputs.py inside this container: the
# reference solution (KERNELBENCH_ORACLE_PATCH, the package's oracle.patch, mounted read-only) is the "fix" role.
#   runs (lib/score_iso.py refcal, 27 runs): correctness runs parent x2 + fix; scored-output reference runs of the
#     parent (official load, plain and with top-5 logprobs); warm-ups parent, fix; 5 ABBA fix/parent pairs
#     interleaved with 5 A/A parent/parent pairs
#   analysis: summarize.py + calib_summary.py (ISO REF, A/A band, witness tolerance, parent settings and median),
#     calib_outputs.py (scored-output thresholds from the fix's and the parent's own variation), correctness
#     reference = the first parent correctness run (the second parent run and the fix run are compared with it)
# Output: /logs/verifier/ref_out/{calib.json, correct_ref.json.gz, out_ref.json.gz, out_ref_lp.json.gz,
#   outcheck_calibration.json, refcal.log}. Copy calib.json and the three .json.gz files to tests/ref/.
# Same GPU / digest checks as test.sh. The ISO calibration's overlay-equivalence pair (fixvenv vs parentvenv) is not
# run: this verifier has no overlays (both roles are full venvs built the same way).
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/opt/python/bin/python3.10; W=/tmp/sv; LOG=/logs/verifier; O=$LOG/ref_out
SP=/opt/vllm-env/lib/python3.10/site-packages
mkdir -p "$LOG" "$O"; rm -rf "$W" "$LOG/runs"; mkdir -p "$W"
exec > >(tee -a "$O/refcal.log") 2>&1
say() { echo "[refcal $(date -u +%T)] $*"; }
die() { say "STOP: $*"; exit 1; }
git config --global --add safe.directory '*' 2>/dev/null || true
G() { "$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2], ""); print(" ".join(v) if isinstance(v, list) else v)' "$TESTS/gate.json" "$1"; }
have=$(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | head -1)
[ "$have" = "$(G gpu_name)" ] || die "GPU 0 is '$have'"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$O/runtime_digest_check.json" || die "runtime digest differs"
find /opt/vllm-env /opt/python/ -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
P=${KERNELBENCH_ORACLE_PATCH:?set KERNELBENCH_ORACLE_PATCH to the package oracle.patch}
cp -a /app/repo "$W/fixrepo" && git -C "$W/fixrepo" apply -p1 "$P" || die "oracle.patch does not apply"
"$PY" -I "$TESTS/lib/candidate.py" noop /app/repo "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tp" "$O/parent_report.json"
"$PY" -I "$TESTS/lib/candidate.py" candidate "$W/fixrepo" "$SP/vllm" "$TESTS/parent_tree.sha256" "$W/tf" "$O/fix_report.json"
"$PY" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["ok"], r; print("fix tree:", r["changed"], r["added"], r["deleted"])' "$O/fix_report.json" || die "fix tree"
bash "$TESTS/lib/iso_gate.sh" "$TESTS" "$W/tp/vllm" "$W/tf/vllm" "$W/gate" > "$O/iso_gate_fix.txt" 2>&1; say "ISO gate on the reference solution: $(tail -1 "$O/iso_gate_fix.txt")"
bash "$TESTS/lib/mkfarm.sh" "$W/vp" "$W/tp/vllm" copy && bash "$TESTS/lib/mkfarm.sh" "$W/vf" "$W/tf/vllm" copy || die "venvs"
cp -a "$TESTS/iso/task" "$W/td" && cp -a "$TESTS/iso/harness" "$W/h" && mkdir -p "$W/t5" "$W/td/calib" || die "stage"
[ -d "$TESTS/iso/bench" ] && cp -a "$TESTS/iso/bench" "$W/t5/bench"
mkdir -p "$LOG/runs"; ln -s "$LOG/runs" "$W/td/calib/runs"
say "runs start"
"$PY" -I "$TESTS/lib/score_iso.py" "$W" "$LOG/runs" "$TESTS/gate.json" refcal
"$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m["ok"], m["fail"]' "$LOG/runs/score_meta.json" || die "a run failed"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$O/runtime_digest_after.json" || die "runtime changed during the runs"
C=$W/td/calib
export P2_AUDIT_NEED_END=1 P2_AUDIT_IGNORE="$(G audit_ignore)" SETTINGS_IGNORE="$(G settings_ignore)"
cp "$LOG/runs/correct_ref1/correct.json" "$C/correct_ref.json"
for n in ref2 fixc; do
  say "correct $n vs ref1: $("$PY" -I "$W/td/compare.py" "$C/correct_ref.json" "$LOG/runs/correct_$n/correct.json" "$(G correct_min_exact)" "$(G correct_tie_nats)" | cut -c1-400)"
done
cp "$LOG/runs/outref/outputs.json" "$C/out_ref.json"; cp "$LOG/runs/outreflp/outputs.json" "$C/out_ref_lp.json"
# as the ISO harness's post_calib.sh: record, scored-output thresholds, record again with the thresholds in place
resum() { "$PY" -I "$W/h/summarize.py" "$W/td" "$LOG/runs" --label cal --calib /dev/null > "$C/summary.json" \
  && "$PY" -I "$W/h/calib_summary.py" "$C/summary.json" "$C/calib.json"; }
resum || die "summarize / calib_summary"
"$PY" -I "$W/h/calib_outputs.py" "$W/td" || die "calib_outputs"
resum || die "summarize / calib_summary (2)"
"$PY" -I - "$C" "$O" <<'PY'
import gzip, json, shutil, sys, os
C, O = sys.argv[1:3]
for f in ("correct_ref.json", "out_ref.json", "out_ref_lp.json"):
    with open(os.path.join(C, f), "rb") as a, gzip.GzipFile(os.path.join(O, f + ".gz"), "wb", mtime=0) as b:
        shutil.copyfileobj(a, b)
for f in ("calib.json", "outcheck_calibration.json", "summary.json"):
    shutil.copyfile(os.path.join(C, f), os.path.join(O, f))
c = json.load(open(os.path.join(C, "calib.json")))
print(json.dumps({"iso_ref_speedup": c.get("ref_speedup"), "fix_pairs": (c.get("fix_pairs") or {}).get("values"),
                  "aa": (c.get("aa") or {}).get("values"), "aa_max_dev": c.get("noise_band"), "witness": c.get("witness"),
                  "outcheck_thresholds": c.get("outcheck_thresholds"), "parent_primary": c.get("parent_primary"),
                  "calibration_flags": c.get("calibration_flags"), "audit_events_trusted_runs": c.get("audit_events_trusted_runs")}, indent=1))
PY
rm -rf "$W/vp" "$W/vf" "$W/tp" "$W/tf" "$W/cache" "$W/fixrepo"
say "REFCAL_DONE"
