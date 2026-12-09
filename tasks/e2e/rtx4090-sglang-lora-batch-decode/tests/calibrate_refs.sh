#!/usr/bin/env bash
# calibrate_refs.sh : make tests/ref/ on the scoring hardware (run once per image and GPU model, before the oracle
# runs that set the anchor). It is the ISO package's calibration job (b3_cal.sh "cal" + cal_analyze.py) inside this
# container: the reference solution (KERNELBENCH_ORACLE_PATCH, the package's oracle.patch, mounted read-only) is the
# "fix" role.
#   runs (lib/score_b3.py refcal, 25 runs): correctness passes parent x2 + fix; warm-ups parent, fix; 5 fix/parent
#     pairs, each followed by an A/A parent/parent pair
#   analysis: REF = median of the 5 fix/parent pairs; A/A max deviation; parent median call time; the correctness
#     reference = the first parent pass (the second parent pass and the fix's must match it exactly); every timed
#     run must produce N x OL tokens per call
# Output: /logs/verifier/ref_out/{calib.json, correct_ref.json.gz, refcal.log}. Copy calib.json and
# correct_ref.json.gz to tests/ref/. Same GPU / digest checks as test.sh.
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
TESTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/opt/python/bin/python3.10; W=/tmp/sv; LOG=/logs/verifier; O=$LOG/ref_out
SP=/opt/sgl-env/lib/python3.10/site-packages
mkdir -p "$LOG" "$O"; rm -rf "$W" "$LOG/runs"; mkdir -p "$W"
exec > >(tee -a "$O/refcal.log") 2>&1
say() { echo "[refcal $(date -u +%T)] $*"; }
die() { say "STOP: $*"; exit 1; }
git config --global --add safe.directory '*' 2>/dev/null || true
G() { "$PY" -I -c 'import json,sys; v=json.load(open(sys.argv[1])).get(sys.argv[2], ""); print(" ".join(v) if isinstance(v, list) else v)' "$TESTS/gate.json" "$1"; }
have=$(timeout 60 nvidia-smi --query-gpu=name --format=csv,noheader -i 0 | head -1)
[ "$have" = "$(G gpu_name)" ] || die "GPU 0 is '$have'"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$O/runtime_digest_check.json" || die "runtime digest differs"
find /opt/sgl-env /opt/python/ -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
P=${KERNELBENCH_ORACLE_PATCH:?set KERNELBENCH_ORACLE_PATCH to the package oracle.patch}
cp -a /app/repo "$W/fixrepo" && git -C "$W/fixrepo" apply -p1 "$P" || die "oracle.patch does not apply"
"$PY" -I "$TESTS/lib/candidate.py" noop /app/repo "$SP/sglang" "$TESTS/parent_tree.sha256" "$W/tp" "$O/parent_report.json"
"$PY" -I "$TESTS/lib/candidate.py" candidate "$W/fixrepo" "$SP/sglang" "$TESTS/parent_tree.sha256" "$W/tf" "$O/fix_report.json"
"$PY" -I -c 'import json,sys; r=json.load(open(sys.argv[1])); assert r["ok"], r; print("fix tree:", r["changed"], r["added"], r["deleted"])' "$O/fix_report.json" || die "fix tree"
bash "$TESTS/lib/iso_gate.sh" "$TESTS" "$W/tp/sglang" "$W/tf/sglang" "$W/gate" > "$O/iso_gate_fix.txt" 2>&1; say "content gate on the reference solution: $(tail -1 "$O/iso_gate_fix.txt")"
bash "$TESTS/lib/mkfarm.sh" "$W/vp" "$W/tp/sglang" copy && bash "$TESTS/lib/mkfarm.sh" "$W/vf" "$W/tf/sglang" copy || die "venvs"
cp -a "$TESTS/b3" "$W/td" || die "stage"
say "runs start"
"$PY" -I "$TESTS/lib/score_b3.py" "$W" "$LOG/runs" "$TESTS/gate.json" refcal
"$PY" -I -c 'import json,sys; m=json.load(open(sys.argv[1])); assert m["ok"], m["fail"]' "$LOG/runs/score_meta.json" || die "a run failed"
"$PY" -I "$TESTS/lib/digest.py" check "$TESTS/runtime_digest.json" "$O/runtime_digest_after.json" || die "runtime changed during the runs"
"$PY" -I - "$LOG/runs" "$O" "$TESTS/gate.json" <<'PY'
import gzip, json, os, shutil, statistics, sys
R, O, gp = sys.argv[1:4]
G = json.load(open(gp)); L = G["load"]; NTOK = int(L["N"]) * int(L["OL"]); REPS = int(L["REPS"])
J = lambda *p: json.load(open(os.path.join(R, *p)))
ref = J("cor_1_parent", "correct.json")
same = lambda a, b: sum(x["ids"] == y["ids"] and x["text"] == y["text"] for x, y in zip(a, b))
cor = {t: f"{same(ref, J(t, 'correct.json'))}/{len(ref)}" for t in ("cor_2_parent", "cor_3_fix")}
sp, aa, pm, fm, toks = [], [], [], [], []
for i in range(1, int(G.get("refcal_pairs", 5)) + 1):
    f = next(J(t, "latency.json") for t in (f"ab{i:02d}_1_fix", f"ab{i:02d}_2_fix") if os.path.isdir(os.path.join(R, t)))
    p = next(J(t, "latency.json") for t in (f"ab{i:02d}_1_parent", f"ab{i:02d}_2_parent") if os.path.isdir(os.path.join(R, t)))
    a1, a2 = J(f"aa{i:02d}_1_parent", "latency.json"), J(f"aa{i:02d}_2_parent", "latency.json")
    sp.append(p["median_s"] / f["median_s"]); aa.append(a2["median_s"] / a1["median_s"])
    pm += [p["median_s"], a1["median_s"], a2["median_s"]]; fm.append(f["median_s"])
    toks += [x["out_tokens_per_rep"] == [NTOK] * REPS for x in (f, p, a1, a2)]
flags = []
if any(v != f"{len(ref)}/{len(ref)}" for v in cor.values()):
    flags.append("correctness passes differ from the first parent pass: " + json.dumps(cor))
if not all(toks):
    flags.append("a timed run did not produce N x OL tokens per call")
c = {"ref_speedup": statistics.median(sp), "fix_pairs": [round(x, 5) for x in sp], "aa": [round(x, 5) for x in aa],
     "noise_band": max(abs(1 - x) for x in aa), "parent_median_s": statistics.median(pm), "fix_median_s": statistics.median(fm),
     "correct_matches": cor, "tokens_ok": all(toks), "calibration_flags": flags}
json.dump(c, open(os.path.join(O, "calib.json"), "w"), indent=1)
with open(os.path.join(R, "cor_1_parent", "correct.json"), "rb") as a, gzip.GzipFile(os.path.join(O, "correct_ref.json.gz"), "wb", mtime=0) as b:
    shutil.copyfileobj(a, b)
print(json.dumps(c, indent=1))
sys.exit(1 if flags else 0)
PY
[ $? = 0 ] || die "calibration flags (see calib.json)"
rm -rf "$W/vp" "$W/vf" "$W/tp" "$W/tf" "$W/cache" "$W/fixrepo"
say "REFCAL_DONE"
