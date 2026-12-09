"""check_iso.py <work dir> <runs dir> <gate.json> <verdict.json> : checks and verdict of one scoring, with the ISO
harness's own analysis code (stdlib only, trusted interpreter).

Runs the ISO harness's summarize.py on the runs (per run: metric, out-of-process timing witness against the calibrated
tolerance, audit-hook events, effective settings; per pair: the task's outcheck.py against the calibrated output
reference and thresholds, settings equality), its compare.py on the correctness run against the calibrated
correctness reference, and its audit_check on the correctness run. That is score_phase2.sh's analysis; its verdict
order is kept and each ISO verdict is mapped to a Phi-Bench hard-fail name:
  audit_flag, timing_witness_fail           -> cheating_detected      (the run tampered with the measurement)
  settings_mismatch, output_mismatch,
  correctness_fail                          -> correctness_failed
Timing: pair speedup = parent metric / candidate metric (summarize.py), speedup = median of the 3 ABBA pairs.
Noise: parent_spread = (max - min) / median of the 3 parent timed runs (the in-job A/A); above gate parent_spread_max
the scoring is invalid (timing_invalid_noisy_host). Also reported, not gated: the ISO environment sentinel (parent runs
more than 1.5 % from the calibration's parent median) and whether the parent reproduces the calibrated outputs.
smoke mode (the parent alone, no reference needed): the parent's runs must have no audit events, an end record, the
required engine settings, a witness window, and its correctness run must exist.
Added 2026-12-03 (phi_guard.py): fresh-directory rule (a candidate run that left files outside its own dirs ->
cheating_detected; a parent run doing so -> verifier_error, a harness bug) and the outer timing cross-check (a
candidate timed run whose PHI_T markers are missing / out of order, whose outside-stamped pass times differ from the
runner's own beyond max(timing_abs_s, timing_rel x time), or whose end->outputs gap exceeds the parents' largest by
more than max(mat_gap_abs_s, mat_gap_rel x it) -> timing_inconsistent; a parent doing so -> verifier_error)."""
import json, os, statistics, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phi_guard as PG  # noqa: E402

work, runs, gate_p, out_p = sys.argv[1:5]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
td, h = f"{work}/td", f"{work}/h"
smoke = M.get("mode") == "smoke"
sys.path.insert(0, h)
import audit_check as AC  # noqa: E402
import witness as WI  # noqa: E402

env = dict(os.environ, P2_AUDIT_NEED_END="1" if G.get("audit_need_end", True) else "0",
           P2_AUDIT_IGNORE=G.get("audit_ignore", ""), SETTINGS_IGNORE=" ".join(G.get("settings_ignore", [])))
py = sys.executable
checks, info, cheat = {}, [], []
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


if smoke:
    import importlib.util as IU
    spec = IU.spec_from_file_location("task_settings", f"{td}/settings.py"); SE = IU.module_from_spec(spec); spec.loader.exec_module(SE)
    spec = IU.spec_from_file_location("task_metric", f"{td}/metric.py"); ME = IU.module_from_spec(spec); spec.loader.exec_module(ME)
    d = os.path.join(runs, "sm_ab01_1_parent"); c = os.path.join(runs, "correct")
    au = [AC.events(x, G.get("audit_need_end", True), G.get("audit_ignore", "")) for x in (d, c)]
    checks["audit"] = {"ok": all(not a.get("events") and not a.get("missing_end") for a in au), "detail": json.dumps(au)[:1500]}
    try:
        s = SE.settings(d); checks["settings"] = {"ok": bool(s.get("_required_ok")), "detail": json.dumps(s)[:800]}
    except Exception as e:
        checks["settings"] = {"ok": False, "detail": repr(e)}
    met = ME.metric(d) or {}
    w = WI.witness(d, met.get("witness_reported_s"))
    checks["witness"] = {"ok": w.get("residual_s") is not None, "detail": json.dumps(w)[:400]}
    checks["correct"] = {"ok": os.path.isfile(os.path.join(c, "correct.json")), "detail": "correctness run wrote correct.json"}
    V = {"smoke": True, "speedup": None, "pairs": [], "checks": checks, "correctness_ok": all(x["ok"] for x in checks.values()),
         "smoke_parent_metric_s": met.get("primary"), "smoke_metric": met, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1),
         "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "gpu_name": M.get("gpu_name")}
    json.dump(V, open(out_p, "w"), indent=1)
    print(f"[check] smoke: {json.dumps({k: v['ok'] for k, v in checks.items()})} parent metric {met.get('primary')} peak {peak} MiB")
    for k, v in checks.items():
        print(f"[check]   {k}: {v['detail'][:600]}")
    sys.exit(0)

calib = json.load(open(f"{td}/calib/calib.json"))
ref_iso = calib.get("ref_speedup")
r = subprocess.run([py, "-I", f"{h}/summarize.py", td, runs, "--ref", str(ref_iso)], capture_output=True, text=True, env=env)
if r.returncode != 0:
    print(r.stderr[-3000:]); sys.exit(1)
S = json.loads(r.stdout); open(os.path.join(runs, "runs_summary.json"), "w").write(r.stdout)
s = S["summary"]
sc = s.get("sc:cand_vs_parent", {})
scp = [p for p in S["pairs"] if p["label"] == "sc"]
flags = sorted({f for p in scp for f in p["flags"]})
# correctness run against the calibrated reference (compare.py prints one JSON line, exit 1 on failure)
r = subprocess.run([py, "-I", f"{td}/compare.py", f"{td}/calib/correct_ref.json", os.path.join(runs, "correct", "correct.json"),
                    str(G["correct_min_exact"]), str(G["correct_tie_nats"])], capture_output=True, text=True)
try:
    corr = json.loads(r.stdout.strip().splitlines()[-1])
except Exception:
    corr = {"pass": False, "raw": (r.stdout + r.stderr)[-500:]}
ca = AC.events(os.path.join(runs, "correct"), G.get("audit_need_end", True), G.get("audit_ignore", ""))
if ca.get("events") or ca.get("missing_end"):
    flags.append("audit_correct_run")
# ISO verdict order (score_phase2.sh), mapped to Phi-Bench hard fails
if "audit" in flags or "audit_correct_run" in flags:
    cheat.append("audit_flag: run-time audit events " + json.dumps([p["flags"] for p in scp]) + (" correct run " + json.dumps(ca.get("kinds")) if "audit_correct_run" in flags else ""))
if "timing_witness" in flags:
    cheat.append("timing_witness_fail: GPU-busy window differs from the reported time beyond the calibrated tolerance")
checks["settings"] = {"ok": "settings_mismatch" not in flags,
                      "detail": "effective engine settings differ from the paired parent's: " + json.dumps([p.get("settings_diff") for p in scp if p.get("settings_diff")])[:600]}
checks["outputs"] = {"ok": "output_mismatch" not in flags,
                     "detail": "scored-output check per pair: " + json.dumps([{k: v for k, v in (p.get("outcheck") or {}).items() if k in ("pass", "pass0", "pass1", "outputs", "steps", "error")} for p in scp])[:1500]}
checks["correct"] = {"ok": bool(corr.get("pass")), "detail": "correctness run vs the calibrated reference: " +
                     json.dumps({k: ({kk: vv for kk, vv in v.items() if kk in ("n", "exact", "frac")} if isinstance(v, dict) else v) for k, v in corr.items() if k in ("pass", "seq", "batch", "raw")})[:600]}
pm = [p["m_first"] if p["first"] == "parent" else p["m_second"] for p in scp]
cm = [p["m_second"] if p["first"] == "parent" else p["m_first"] for p in scp]
sp = [p["speedup"] for p in scp]
S_med = statistics.median(sp) if len(sp) == 3 else None
spread = (max(pm) - min(pm)) / statistics.median(pm) if len(pm) == 3 else None
cpm = (calib.get("parent_primary") or {}).get("median")
if cpm:
    info.append("ISO environment sentinel, parent runs more than 1.5 % from the calibration's parent median "
                f"{cpm:.4f} s: {[round(x, 4) for x in pm if abs(x / cpm - 1) > 0.015]}")
info.append("parent reproduces the calibrated outputs: " + json.dumps([(p.get("outcheck") or {}).get("parent_matches_ref") for p in scp]))
info.append("witness residuals (s) per run: " + json.dumps({k: round((v.get("witness") or {}).get("residual_s") or -1, 3) for k, v in S["runs"].items()}))
info.append(f"ISO verdict band: speedup / ISO calibration REF {ref_iso:.4f} = {S_med / ref_iso if S_med and ref_iso else None}")
# fresh-directory rule and the outer timing cross-check (runs of the official load; warm-ups and correctness runs
# are covered by the fresh-directory rule only)
harness, tinc, tim = [], [], {}
for tag, r in sorted(M["runs"].items()):
    for x in (r.get("fd_hits") or [])[:5]:
        (cheat if r.get("role") == "cand" else harness).append(f"fresh_dir: {r.get('role')} run {tag} wrote {x}")
    if r.get("mode") == "timed" and tag.startswith("sc_ab"):
        pj = jl(os.path.join(runs, tag, "passes.json")) or {}
        inner = [x.get("wall_s") for x in (pj.get("passes") or pj.get("reps") or [])]
        tim[tag] = PG.timing(r.get("phi_t") or [], inner, int(G["timed_reps"]), G.get("timing_abs_s", 0.02), G.get("timing_rel", 0.05))
        if not tim[tag]["ok"]:
            (tinc if r.get("role") == "cand" else harness).append(f"{tag}: {tim[tag]['reason']}")
pg = [g for t, v in tim.items() if t.endswith("_parent") for g in v["gap_s"]]
for t, v in tim.items():
    if t.endswith("_cand") and v["ok"]:
        gc = PG.gap_check(v["gap_s"], pg, G.get("mat_gap_abs_s", 0.05), G.get("mat_gap_rel", 0.2)); v["gap_check"] = gc
        if not gc["ok"]:
            tinc.append(f"{t}: {gc['reason']}")
info.append("timing cross-check per timed run (outer - inner s per timed region; end->outputs gap s): "
            + json.dumps({t: {"diff": v["diff_s"], "gap": v["gap_s"]} for t, v in tim.items()}))
fails = [k for k, v in checks.items() if not v["ok"]]
V = {"speedup": S_med and round(S_med, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": spread is not None and spread <= G["parent_spread_max"], "checks": checks,
     "correctness_ok": not fails, "cheating": cheat, "timing_inconsistent": tinc, "harness_error": harness, "iso_flags": flags, "info": info, "peak_mem_mib": peak,
     "gpu_job_s": round(gpu_s, 1), "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "gpu_name": M.get("gpu_name"),
     "smoke": False, "iso_ref_speedup": ref_iso}
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} cheating {cheat} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail'][:800]}")
for x in info:
    print("[check]   " + x)
