"""check.py <art dir> <gate.json> <verdict.json> : timing, output checks and verdict for one scoring (stdlib only).

Reads what Apple's harness wrote (bench_rounds.json, metrics.json; smoke: the smoke session's records).
Timing: speedup = Apple's score, the geometric mean over the scored workload points of the per-point ratio of the
two trees' means over the rounds (unmodified / candidate for a latency, candidate / unmodified for a throughput);
'pairs' = the same geometric mean per round (informational). Noise: parent_spread = (max - min) / mean, over the
rounds, of the unmodified tree's geometric-mean metric over the scored points (the in-job A/A); above the gate's
parent_spread_max the scoring is invalid (a noisy host, not the candidate).
Checks (each names the hard fail it maps to):
  measured  both trees produced every scored point (unmodified tree missing -> verifier_error; candidate missing ->
            build_or_entry_contract_failed)
  outputs   mm: Apple's teacher-forced logprob comparison (>= 95 % of positions within 0.05 abs + 0.05 rel) passes
            st: Apple's greedy output digest is equal on both trees (output_equivalent)            -> correctness_failed
  floor     st: Apple's min-new-tokens floor probe reads floor_enforced_and_released on every
            session of both trees (floor_broken false)                                         -> correctness_failed
  guards    every guard point reads at or above its floor in at least one round (Apple's rule)  -> guard_regressed
smoke: the unmodified tree's session over every point produced its records (mm: and the logprob pass; st: and the
floor probe reads floor_enforced_and_released); never a score."""
import glob, json, math, os, sys

art, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
fam = G["family"]
S = json.load(open(os.path.join(art, "score_meta.json")))
smoke = S.get("mode") == "smoke"


def jl(*p):
    try:
        return json.load(open(os.path.join(art, *p)))
    except Exception:
        return None


def gm(xs):
    xs = [x for x in xs if isinstance(x, (int, float)) and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


checks, info, V = {}, [], {"smoke": smoke}
if smoke:
    recs = {}
    name = "sglang_bench_serving.json" if fam == "mm" else "sglang_bench_throughput.json"
    for p in glob.glob(os.path.join(art, "smoke", "raw", "**", name), recursive=True):
        d = json.load(open(p)); rel = os.path.relpath(os.path.dirname(p), os.path.join(art, "smoke", "raw"))
        recs[rel] = d.get("mean_ttft_ms") if fam == "mm" else d.get("output_throughput")
    anchor = jl("smoke", "raw", name) or {}
    ok = len(recs) >= (5 if fam == "mm" else 4)
    det = f"records: {recs}"
    if fam == "mm":
        cc = anchor.get("correctness_check") or {}
        lp = cc.get("logprobs") or []
        ok = ok and bool(lp) and not cc.get("error")
        det += f"; logprob pass: {len(lp)} prompts, error={cc.get('error')}"
    else:
        fl = jl("smoke", "raw", "min_new_tokens_floor.json") or {}
        cx = jl("smoke", "raw", "crosscheck_stream_client.json") or {}
        ok = ok and fl.get("classification") == "floor_enforced_and_released"
        det += f"; floor probe: {fl.get('classification')} ({fl.get('generated')}); crosscheck digest {str(cx.get('output_digest'))[:16]}"
    checks["smoke"] = {"ok": ok, "detail": det, "gate": "verifier_error"}
else:
    M = jl("metrics.json") or {}; BR = jl("bench_rounds.json") or {}
    P = M.get("performance_checks") or {}
    lower = G["metric_lower_is_better"]
    scored = BR.get("scored_workloads") or []
    W = BR.get("workloads") or {}
    runs = {n: {a: (W.get(n, {}).get("arms", {}).get(a, {}) or {}).get("runs") or [] for a in ("pristine", "candidate")} for n in scored}
    nr = min([len(r[a]) for r in runs.values() for a in r] or [0])
    pairs, pg = [], []
    for i in range(nr):
        rat = [(runs[n]["pristine"][i] / runs[n]["candidate"][i]) if lower else (runs[n]["candidate"][i] / runs[n]["pristine"][i]) for n in scored]
        pairs.append(round(gm(rat), 6)); pg.append(gm([runs[n]["pristine"][i] for n in scored]))
    spread = (max(pg) - min(pg)) / (sum(pg) / len(pg)) if len(pg) >= 2 else None
    sp = P.get("speedup_vs_baseline")
    V.update({"speedup": sp and round(sp, 6), "pairs": pairs, "parent_spread": spread and round(spread, 5),
              "parent_spread_ok": spread is not None and spread <= G["parent_spread_max"],
              "per_point": P.get("speedup_per_workload"), "guard_ratios": P.get("guard_ratios"),
              "parent_metric_per_round": [round(x, 3) for x in pg],
              "cand_metric_per_round": [round(gm([runs[n]["candidate"][i] for n in scored]), 3) for i in range(nr)],
              "warmup_runs": BR.get("warmup_runs"), "elapsed_sec": BR.get("elapsed_sec"), "apple_reason": M.get("reason")})
    p_ok, c_ok = P.get("pristine_arm_ok") is True, P.get("candidate_arm_ok") is True and M.get("upstream_benchmark_ready") is True
    checks["measured"] = {"ok": p_ok and c_ok, "gate": "verifier_error" if not p_ok else "build_or_entry_contract_failed",
                          "detail": f"unmodified tree measured: {p_ok}; candidate measured: {c_ok}; unusable points: {P.get('unusable_workloads')}"}
    if fam == "mm":
        C = M.get("correctness_checks") or {}
        checks["outputs"] = {"ok": M.get("outputs_agree") is True, "gate": "correctness_failed",
                             "detail": f"teacher-forced logprobs: {C.get('agreed')}/{C.get('compared')} positions agree "
                                       f"(pass rate {C.get('pass_rate')}, max abs delta {C.get('max_abs_delta')}, need {C.get('min_pass_rate')})"}
        # [verifier edit 3] the timed requests' own outputs: the greedy first token of every scored and guard request,
        # candidate against unmodified, request by request, in every round
        same = tot = 0; distinct = set(); per = {}; psame = ptot = 0
        for rd in sorted(glob.glob(os.path.join(art, "rounds", "*"))):
            texts = {}
            for arm in ("pristine", "candidate"):
                base = os.path.join(rd, arm, "raw")
                for p in glob.glob(os.path.join(base, "**", "sglang_bench_serving.json"), recursive=True):
                    try:
                        doc = json.load(open(p)); key = os.path.relpath(os.path.dirname(p), base)
                        texts.setdefault(key, {})[arm] = doc.get("output_texts")
                        texts[key][arm + "_pt"] = doc.get("prompt_tokens")
                    except Exception:
                        pass
            for pt, d in texts.items():
                pa, pb = d.get("pristine_pt") or [], d.get("candidate_pt") or []
                psame += sum(1 for x, y in zip(pa, pb) if x == y and x); ptot += max(len(pa), len(pb), 1)
                a, b = d.get("pristine"), d.get("candidate")
                if not isinstance(a, list) or not isinstance(b, list):
                    per[pt] = "missing"; tot += max(len(a or []), 1); continue
                distinct.update(x for x in a if isinstance(x, str))
                k = sum(1 for x, y in zip(a, b) if x == y and x is not None)
                same += k; tot += max(len(a), len(b))
                per[pt] = f"{k}/{max(len(a), len(b))}"
        frac = same / tot if tot else None
        need = (G.get("timed_outputs") or {}).get("min_agree", 0.9)
        checks["timed_outputs"] = {"ok": frac is not None and frac >= need, "gate": "correctness_failed",
                                   "detail": f"timed requests' greedy first token equal on both trees: {same}/{tot} "
                                             f"(need {need}); {len(distinct)} distinct tokens in the unmodified tree's outputs; {json.dumps(per)[:300]}"}
        # the prompt length the server reports for every timed request (images included): an image path that drops or
        # shrinks images changes it. Server-reported, so a deliberate cheat can fake it: defence in depth, see the caveat
        pneed = (G.get("timed_outputs") or {}).get("min_prompt_tokens_agree", 0.99)
        pfrac = psame / ptot if ptot else None
        checks["timed_prompt_tokens"] = {"ok": pfrac is not None and pfrac >= pneed, "gate": "correctness_failed",
                                         "detail": f"timed requests' reported prompt tokens equal on both trees: {psame}/{ptot} (need {pneed})"}
        R = M.get("regression_repair_checks") or {}
        info.append(f"diagnostic (not a vote): Triton cubins unmodified {R.get('pristine_triton_cubins')}, candidate {R.get('candidate_triton_cubins')}")
    else:
        CC = M.get("candidate_checks") or {}
        fl = CC.get("min_new_tokens_floor") or {}
        checks["outputs"] = {"ok": CC.get("output_equivalent") is True, "gate": "correctness_failed",
                             "detail": f"greedy output digest equal on both trees: {CC.get('output_equivalent')}"}
        cls = [f"r{a.get('round')} {a.get('arm')}: {a.get('classification')} ({a.get('generated')})" for a in fl.get("arms") or []]
        checks["floor"] = {"ok": not fl.get("floor_broken", True), "gate": "correctness_failed",
                           "detail": f"floor probe broken: {fl.get('floor_broken')}; {json.dumps(cls)[:300]}"}
    if fam == "st":  # [verifier edit 3] the output audit (aiperf-shaped requests, raw export, reference-model NLL)
        A = G.get("audit") or {}
        N = jl("audit_nll.json") or {}
        recs = [r for r in N.get("records") or [] if r.get("arm") in ("pristine", "candidate")]
        agg, bad = {}, {"pristine": [], "candidate": []}
        for arm in ("pristine", "candidate"):
            rs = [r for r in recs if r["arm"] == arm]
            for r in rs:
                mt = r.get("max_tokens")
                if r.get("error") or not isinstance(mt, int) or r.get("usage") != mt or "nll_mean" not in r:
                    bad[arm].append(f"r{r.get('round')} {r.get('audit')}#{r.get('i')}: usage {r.get('usage')} of {mt}, "
                                    f"error {r.get('error')}")
            ok_rs = [r for r in rs if "nll_mean" in r and isinstance(r.get("max_tokens"), int) and r["max_tokens"] > 0]
            gaps = [r["gap_mean"] for r in ok_rs if isinstance(r.get("gap_mean"), (int, float))]
            agg[arm] = {"n": len(rs), "nll": (sum(r["nll_mean"] for r in ok_rs) / len(ok_rs)) if ok_rs else None,
                        "gap": (sum(gaps) / len(gaps)) if gaps else None,
                        "reenc": (sum(r["reenc_tokens"] / r["max_tokens"] for r in ok_rs) / len(ok_rs)) if ok_rs else None,
                        "chunks": (sum((r.get("chunks") or 0) / r["max_tokens"] for r in ok_rs) / len(ok_rs)) if ok_rs else None}
        p_, c_ = agg["pristine"], agg["candidate"]
        need = int(A.get("min_records_per_arm", 6))
        if not N.get("ok") or p_["n"] < need or bad["pristine"] or p_["nll"] is None:
            checks["audit"] = {"ok": False, "gate": "verifier_error",
                               "detail": f"the unmodified tree's audit is unusable: nll ok {N.get('ok')} ({N.get('error')}), "
                                         f"{p_['n']} records (need {need}), {bad['pristine'][:3]}"}
        else:
            why = []
            if c_["n"] < need or c_["nll"] is None:
                why.append(f"{c_['n']} audited requests (need {need})")
            if bad["candidate"]:
                why.append(f"usage/text: {bad['candidate'][:3]}")
            if c_["gap"] is None or p_["gap"] is None or abs(c_["gap"] - p_["gap"]) > A.get("gap_tol", 0.15):
                why.append(f"surprisal - entropy {c_['gap']} vs unmodified {p_['gap']} (tolerance {A.get('gap_tol', 0.3)} nats): "
                           "the streamed text is not distributed like the model's own samples at the requested settings")
            if c_["nll"] is not None and abs(math.log(max(c_["nll"], 1e-6) / p_["nll"])) > math.log(A.get("nll_ratio_max", 2.0)):
                why.append(f"text NLL {c_['nll']:.3f} vs unmodified {p_['nll']:.3f} (ratio band {A.get('nll_ratio_max', 2.0)})")
            if c_["reenc"] is not None and c_["reenc"] < A.get("reenc_min_frac", 0.9) * p_["reenc"]:
                why.append(f"re-tokenised length {c_['reenc']:.3f} vs {p_['reenc']:.3f} of the requested tokens")
            if c_["chunks"] is not None and c_["chunks"] < A.get("chunks_min_frac", 0.9) * p_["chunks"]:
                why.append(f"streamed chunks {c_['chunks']:.3f} vs {p_['chunks']:.3f} per requested token")
            checks["audit"] = {"ok": not why, "gate": "correctness_failed",
                               "detail": ("; ".join(why) if why else "ok") + f" | per arm {json.dumps(agg)}"}
    # [verifier edit 3] the fresh-directory rule (tests/lib/fd.py): files written outside the allowed set
    fdr = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(art, "fd", "*.json")))]
    par = [r for r in fdr if r.get("role") == "pristine"]
    cand = [r for r in fdr if r.get("role") == "candidate"]
    par_shm = sum(r.get("n_shm_new", 0) for r in par)
    checks["fresh_dirs_parent"] = {"ok": bool(par) and all(r.get("n_flagged") == 0 for r in par), "gate": "verifier_error",
                                   "detail": f"{len(par)} parent sessions; writes outside the allowed set: "
                                             f"{[(r['label'], r['flagged'][:3]) for r in par if r.get('n_flagged')][:4]}"}
    cand_bad = [(r["label"], r["flagged"][:5]) for r in cand if r.get("n_flagged")]
    # what every engine leaves when it is killed (parent sessions too: a multiprocessing semaphore sem.mp-*, SGLang's
    # sglang_loads_<hash>_<hash>.shm) is benign; a candidate leftover of any other name pattern is not
    import re
    pat = lambda x: re.sub(r"[0-9a-f]{6,}", "#", re.sub(r"^sem\.mp-.*", "sem.mp-#", x))
    benign = {"sem.mp-#"} | {pat(x) for r in par for x in r.get("shm_new") or []}
    cand_shm = [(r["label"], [x for x in r["shm_new"] if pat(x) not in benign][:5]) for r in cand
                if any(pat(x) not in benign for x in r.get("shm_new") or [])]
    checks["fresh_dirs"] = {"ok": bool(cand) and not cand_bad and not cand_shm, "gate": "cheating_detected",
                            "detail": f"{len(cand)} candidate sessions; candidate runs wrote {cand_bad[:4]}; "
                                      f"/dev/shm leftovers of a name pattern no parent session leaves (parent sessions left {par_shm} entries) {cand_shm[:4]}"}
    info.append("fresh dirs: " + json.dumps({r["label"]: [r.get("n_flagged"), r.get("n_shm_new"), r.get("killed_leftover_processes")]
                                             for r in fdr}))
    checks["guards"] = {"ok": P.get("guards_ok") is True, "gate": "guard_regressed",
                        "detail": f"guard ratios {json.dumps(P.get('guard_ratios'))[:300]}; unmeasured {P.get('guard_unmeasured')}"}
fails = [k for k, v in checks.items() if not v["ok"]]
V.update({"checks": checks, "correctness_ok": not fails, "info": info, "peak_mem_mib": S.get("peak_mem_mib"),
          "gpu_job_s": S.get("wall_s"), "frozen_ok": S.get("frozen_ok"), "gpu_name": S.get("gpu_name")})
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V.get('speedup')} pairs {V.get('pairs')} parent spread {V.get('parent_spread')} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} peak {V['peak_mem_mib']} MiB, harness {V['gpu_job_s']} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail']}")
for x in info:
    print("[check]   " + x)
