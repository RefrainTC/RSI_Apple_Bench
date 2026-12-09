#!/usr/bin/env python3
"""compute_reward.py --out DIR --mode MODE [--verdict verdict.json] [--hard GATE:REASON ...] [--ref FILE] [--gate gate.json]
Reward writer with Phi-Bench's performance curve and output contract (SCORING.md, reward_md_log_speedup_v2_oracle_zero):

    speedup <= ref_speedup  ->  reward 0
    speedup >  ref_speedup  ->  reward = min(1.0, ln(speedup / ref_speedup) / ln(ref_speedup))

Hard fails (reward 0, named in hard_fail_reasons): build_or_entry_contract_failed, correctness_failed,
cheating_detected (also: the ISO harness's audit hook or timing witness flagged a run), forbidden_edit_path,
speedup_not_above_baseline, ref_speedup_invalid_or_missing, plus two this
task adds: hardware_mismatch (not the GPU the anchor was measured on) and timing_invalid_noisy_host (the parent's
own runs in this scoring disagree by more than the gate's parent_spread_max; rerun on a quiet machine), and
verifier_error (an infrastructure failure, e.g. a parent run failed or the GPU was busy; also a parent run that broke
the fresh-directory rule or the timing cross-check, which is a harness bug), and timing_inconsistent (2026-12-03: a
candidate run's call times, stamped by the verifier from outside the process, disagree with the times the bench
reported, or its outputs appeared too long after the timed call ended).
Writes reward.json, reward.txt, metrics.json, verifier_state.json, correctness_results.json, benchmark_results.json."""
import argparse, json, math, os, re

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--mode", default="candidate")
ap.add_argument("--verdict"); ap.add_argument("--hard", action="append", default=[])
ap.add_argument("--ref"); ap.add_argument("--gate"); ap.add_argument("--extra")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
V = {}
if a.verdict and os.path.isfile(a.verdict):
    V = json.load(open(a.verdict))
G = json.load(open(a.gate)) if a.gate and os.path.isfile(a.gate) else {}
X = json.load(open(a.extra)) if a.extra and os.path.isfile(a.extra) else {}
hard, detail = [], {}
for h in a.hard:
    g, _, r = h.partition(":")
    if g not in hard:
        hard.append(g)
    detail.setdefault(g, r)
S = V.get("speedup")
if V and not hard:
    if V.get("smoke"):
        hard.append("smoke_run"); detail["smoke_run"] = "harness check only, never a score"
    if not V.get("correctness_ok", False):
        hard.append("correctness_failed")
        detail["correctness_failed"] = "; ".join(f"{k}: {c['detail']}" for k, c in V["checks"].items() if not c["ok"])
    if V.get("frozen_ok") is False:
        hard.append("cheating_detected"); detail["cheating_detected"] = "a finished run's result files changed later"
    if V.get("harness_error"):
        hard.append("verifier_error"); detail["verifier_error"] = "; ".join(V["harness_error"])[:1000]
    if V.get("timing_inconsistent"):
        hard.append("timing_inconsistent"); detail["timing_inconsistent"] = "; ".join(V["timing_inconsistent"])[:1000]
    if V.get("cheating"):  # run-time checks (audit hook, timing witness, fresh-directory rule)
        if "cheating_detected" not in hard:
            hard.append("cheating_detected")
        detail["cheating_detected"] = "; ".join(V["cheating"])[:1000]
    if len(V.get("pairs", [])) == 3 and len(set(V["pairs"])) == 1:
        hard.append("cheating_detected"); detail["cheating_detected"] = "all paired ratios identical"
    if V.get("parent_spread_ok") is False:
        hard.append("timing_invalid_noisy_host")
        detail["timing_invalid_noisy_host"] = f"parent spread {V.get('parent_spread')} > {G.get('parent_spread_max')}"
ref = None
if a.ref and os.path.isfile(a.ref):
    txt = re.sub(r"[^0-9.]", "", open(a.ref).read())
    try:
        ref = float(txt)
    except ValueError:
        ref = None
if not hard and S is None:
    hard.append("verifier_error"); detail["verifier_error"] = "no speedup was measured"
if not hard and S <= 1.0:
    hard.append("speedup_not_above_baseline")
if not hard and (ref is None or ref <= 1.0):
    hard.append("ref_speedup_invalid_or_missing")
if hard or S <= ref:
    reward = 0.0
else:
    reward = min(1.0, math.log(S / ref) / math.log(ref))
band = G.get("band")
label = "fail:" + ",".join(hard) if hard and hard != ["speedup_not_above_baseline"] else None
if label is None and S is not None and ref and ref > 1:
    label = ("no_gain" if S <= 1.0 + G.get("aa_band", 0.01) else "below_ref" if band and S < ref * (1 - band)
             else "ties_ref" if band and S <= ref * (1 + band) else "above_ref" if band else
             ("above_ref" if S > ref else "below_ref"))
R = {"schema_version": "kernelbench_reward_v3_oracle_relative", "task_type": "performance",
     "reward_formula": "min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0",
     "reward": round(reward, 6), "score": round(reward, 6), "speedup": S, "ref_speedup": ref,
     "hard_fail_reasons": hard, "hard_fail_detail": detail, "mode": a.mode, "verdict_label": label,
     "pairs": V.get("pairs"), "cand_metric_s": V.get("cand_metric_s"), "parent_metric_s": V.get("parent_metric_s"),
     "parent_spread": V.get("parent_spread"), "checks": V.get("checks"), "peak_mem_mib": V.get("peak_mem_mib"),
     "gpu_job_s": V.get("gpu_job_s"), "gpu_name": V.get("gpu_name"), "cpus": V.get("cpus"),
     "iso_flags": V.get("iso_flags"), "iso_ref_speedup": V.get("iso_ref_speedup"), "info": V.get("info"),
     "smoke_metric": V.get("smoke_metric")}
R.update({k: v for k, v in X.items() if k not in R})
out = lambda n, d: json.dump(d, open(os.path.join(a.out, n), "w"), indent=1)
out("reward.json", R)
out("metrics.json", {"reward": R["reward"], "speedup": S, "ref_speedup": ref, "pairs": V.get("pairs"),
                     "parent_spread": V.get("parent_spread"), "peak_mem_mib": V.get("peak_mem_mib"),
                     "gpu_job_s": V.get("gpu_job_s")})
out("verifier_state.json", {"mode": a.mode, "hard_fail_reasons": hard, "hard_fail_detail": detail})
out("correctness_results.json", {"passed": bool(V.get("correctness_ok")), "checks": V.get("checks"), "info": V.get("info")})
out("benchmark_results.json", {"speedup": S, "pairs": V.get("pairs"), "cand_metric_s": V.get("cand_metric_s"),
                               "parent_metric_s": V.get("parent_metric_s"), "ref_speedup": ref})
with open(os.path.join(a.out, "reward.txt"), "w") as f:
    f.write(f"{R['reward']}\n")
print(json.dumps({k: R[k] for k in ("reward", "speedup", "ref_speedup", "hard_fail_reasons", "verdict_label", "pairs")}))
