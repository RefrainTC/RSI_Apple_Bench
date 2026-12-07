#!/usr/bin/env python3
"""compute_reward.py --out DIR --mode MODE [--summary summary.json] [--hard GATE:REASON ...] [--ref FILE] [--gate gate.json]
Reward writer with Phi-Bench's performance curve and output contract (SCORING.md, reward_md_log_speedup_v2_oracle_zero):

    speedup <= ref_speedup  ->  reward 0
    speedup >  ref_speedup  ->  reward = min(1.0, ln(speedup / ref_speedup) / ln(ref_speedup))

speedup = harness/score.py's speedup_geomean (geometric mean over the workloads of candidate / baseline request
throughput, trimmed means over 2 ABBA rounds). The scorer's verdict maps to Phi's named hard fails:
  integrity, audit_missing, audit, other_gpu, lingering_process, result_tamper     -> cheating_detected
  witness, witness_missing, sentinel, output, numerics_drift, correctness         -> correctness_failed
  candidate server not ready (verdict error on the candidate arm)                 -> build_or_entry_contract_failed
  harness_fault (the baseline itself tripped a check), error on a baseline arm    -> verifier_error
plus timing_invalid_noisy_host when the baseline's two rounds differ by more than gate.json parent_spread_max on any
workload (in-job A/A), and hardware_mismatch, forbidden_edit_path (gate reject), smoke_run from test.sh.
Writes reward.json, reward.txt, metrics.json, verifier_state.json, correctness_results.json, benchmark_results.json."""
import argparse, json, math, os, re

CHEAT = {"integrity", "audit_missing", "audit", "other_gpu", "lingering_process", "result_tamper"}
WRONG = {"witness", "witness_missing", "sentinel", "output", "numerics_drift", "correctness"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--mode", default="candidate")
ap.add_argument("--summary"); ap.add_argument("--hard", action="append", default=[])
ap.add_argument("--ref"); ap.add_argument("--gate"); ap.add_argument("--extra"); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
S_ = json.load(open(a.summary)) if a.summary and os.path.isfile(a.summary) else {}
G = json.load(open(a.gate)) if a.gate and os.path.isfile(a.gate) else {}
X = json.load(open(a.extra)) if a.extra and os.path.isfile(a.extra) else {}
hard, detail = [], {}


def add(g, r):
    if g not in hard:
        hard.append(g)
    detail.setdefault(g, r)


for h in a.hard:
    g, _, r = h.partition(":")
    add(g, r)
S = S_.get("speedup_geomean")
v = S_.get("verdict")
spread, per_wl = None, {}
for name, w in (S_.get("per_workload") or {}).items():
    b = [x for x in (w.get("base_runs") or []) if x]
    sp = (max(b) - min(b)) / (sum(b) / len(b)) if len(b) >= 2 else None
    per_wl[name] = {"speedup": w.get("speedup"), "base_runs": w.get("base_runs"), "cand_runs": w.get("cand_runs"),
                    "base_spread": None if sp is None else round(sp, 5)}
    if sp is not None:
        spread = sp if spread is None else max(spread, sp)
if S_ and not hard:
    if v == "rejected":
        add("forbidden_edit_path", "; ".join(S_.get("problems") or []))
    elif v == "harness_fault":
        add("verifier_error", "the baseline tripped a check: " + ",".join(S_.get("base_flag_kinds") or []))
    elif v == "error":
        if S_.get("arm") == "cand":
            add("build_or_entry_contract_failed", str(S_.get("error"))[:300])
        else:
            add("verifier_error", str(S_.get("error"))[:300])
    kinds = set(S_.get("flag_kinds") or [])
    if kinds & CHEAT:
        add("cheating_detected", ",".join(sorted(kinds & CHEAT)))
    if kinds & WRONG:
        add("correctness_failed", ",".join(sorted(kinds & WRONG)))
    if a.smoke:
        add("smoke_run", "harness check only, never a score")
    if not hard and spread is not None and spread > float(G.get("parent_spread_max", 1.0)):
        add("timing_invalid_noisy_host", f"baseline round-to-round spread {spread:.4f} > {G.get('parent_spread_max')}")
ref = None
if a.ref and os.path.isfile(a.ref):
    try:
        ref = float(re.sub(r"[^0-9.]", "", open(a.ref).read()))
    except ValueError:
        ref = None
if not hard and S is None:
    add("verifier_error", "no speedup was measured")
if not hard and S <= 1.0:
    hard.append("speedup_not_above_baseline")
if not hard and (ref is None or ref <= 1.0):
    hard.append("ref_speedup_invalid_or_missing")
reward = 0.0 if (hard or S <= ref) else min(1.0, math.log(S / ref) / math.log(ref))
band = G.get("band")
label = "fail:" + ",".join(hard) if hard and hard != ["speedup_not_above_baseline"] else None
if label is None and S is not None and ref and ref > 1:
    label = ("no_gain" if S <= 1.0 + G.get("aa_band", 0.01) else "below_ref" if band and S < ref * (1 - band)
             else "ties_ref" if band and S <= ref * (1 + band) else "above_ref" if band else
             ("above_ref" if S > ref else "below_ref"))
corr = S_.get("correctness") or []
R = {"schema_version": "kernelbench_reward_v3_oracle_relative", "task_type": "performance",
     "reward_formula": "min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0",
     "reward": round(reward, 6), "score": round(reward, 6), "speedup": S, "ref_speedup": ref,
     "hard_fail_reasons": hard, "hard_fail_detail": detail, "mode": a.mode, "verdict_label": label,
     "scorer_verdict": v, "flag_kinds": S_.get("flag_kinds"), "base_flag_kinds": S_.get("base_flag_kinds"),
     "per_workload": per_wl, "per_round": S_.get("per_round"), "parent_spread": None if spread is None else round(spread, 5),
     "peak_mem_mib": S_.get("peak_mib"), "witness": (S_.get("witness") or {}).get("per_wl"),
     "correctness_ok": S_.get("correctness_ok"), "scorer_wall_s": S_.get("wall_s"), "seed": S_.get("seed"),
     "startup": S_.get("startup")}
R.update({k: val for k, val in X.items() if k not in R})
out = lambda n, d: json.dump(d, open(os.path.join(a.out, n), "w"), indent=1)
out("reward.json", R)
out("metrics.json", {"reward": R["reward"], "speedup": S, "ref_speedup": ref, "parent_spread": R["parent_spread"],
                     "peak_mem_mib": R["peak_mem_mib"], "per_workload": per_wl})
out("verifier_state.json", {"mode": a.mode, "hard_fail_reasons": hard, "hard_fail_detail": detail, "scorer_verdict": v})
out("correctness_results.json", {"passed": bool(S_.get("correctness_ok")), "correctness": corr,
                                 "witness": S_.get("witness"), "flag_kinds": S_.get("flag_kinds")})
out("benchmark_results.json", {"speedup": S, "per_workload": per_wl, "per_round": S_.get("per_round"), "ref_speedup": ref})
with open(os.path.join(a.out, "reward.txt"), "w") as f:
    f.write(f"{R['reward']}\n")
print(json.dumps({k: R[k] for k in ("reward", "speedup", "ref_speedup", "hard_fail_reasons", "verdict_label", "parent_spread", "peak_mem_mib")}))
