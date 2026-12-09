"""check.py <runs dir> <gate.json> <verdict.json> : timing, output checks and verdict for one scoring (stdlib only).

Timing: pair speedup = parent metric / candidate metric (metric = median rep wall time over the timed reps);
speedup = median of the 3 ABBA pairs. Noise: parent_spread = (max - min) / median of the 3 parent timed runs (the
in-job A/A); it must be <= gate parent_spread_max, otherwise the scoring is invalid (a noisy host, not the candidate).
Output checks (any failure = correctness_failed). This task's outputs must equal the unmodified engine's exactly:
  counts    every timed rep's output token count equals the paired parent run's
  settings  the live engine's ServerArgs equal the paired parent's (gate settings_ignore excepted), in the timed pairs
            and the correctness pass
  exact     every timed rep's output digest equals the paired parent run's (gate exact_note says what it covers)
  correct_batch  (tasks whose bench writes correct_batch.json) the batched part of the correctness pass, compared
            with the parent's by the logprob_topk rule below
  correct   the correctness pass on fixed text prompts, compared with the parent's pass of the same scoring
            (gate correct_rule):
              logprob_topk  token ids identical; every returned logprob (sampled token, top-k, fixed token ids) within
                            lp_tol nats; a top-k id may differ only where its value ties the k-th value within lp_tol
              ids_lp        token ids identical and every sampled-token logprob within lp_tol nats; if the parent's own
                            pass drifted, a candidate pass equal to the recorded reference pass (tests/ref_correct.json)
                            also passes
Timing cross-check (timing_inconsistent): the rep times come from inside the run's process, so they are compared with
the verifier's own clock. The bench prints "PHI_T start|end|mat <rep>" around every timed rep (mat = after it has
serialised the outputs it digests); score.py stamps each line as it arrives. For every timed rep of every timed run:
markers complete and in order, |outer end-start - inner rep time| <= max(20 ms, 5 %), and (candidate) end->mat gap <=
the parents' largest gap + max(50 ms, 20 %) (outputs returned before the work was done). A parent run failing it is a
harness problem (verifier_error).
smoke mode (VERIFY_SMOKE=1): parent runs only; reports the correctness pass (and, with ref_correct.json, whether it
reproduces the reference pass); never a score."""
import json, os, statistics, sys

runs, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
smoke = M.get("mode") == "smoke"
TESTS = os.path.dirname(os.path.abspath(gate_p))


def jl(d, f):
    try:
        return json.load(open(os.path.join(runs, d, f)))
    except Exception:
        return None


info = []
pairs = [("ab01_1_cand", "ab01_2_parent"), ("ab02_2_cand", "ab02_1_parent"), ("ab03_1_cand", "ab03_2_parent")]
sp, cm, pm = [], [], []
for c, p in pairs:
    lc, lp = jl(c, "latency.json"), jl(p, "latency.json")
    if lc and lp:
        sp.append(lp["metric_s"] / lc["metric_s"]); cm.append(lc["metric_s"]); pm.append(lp["metric_s"])
S = statistics.median(sp) if len(sp) == 3 else None
spread = (max(pm) - min(pm)) / statistics.median(pm) if len(pm) == 3 else None
ign = set(G.get("settings_ignore", []))
tol = G.get("lp_tol", 1e-3)


def settings_diff(c, p):
    a, b = jl(c, "settings.json"), jl(p, "settings.json")
    if a is None or b is None or "error" in a or "error" in b:
        return ["<missing settings.json>"]
    return sorted(k for k in set(a) | set(b) if k not in ign and a.get(k) != b.get(k))


def cmp_logprob_topk(cc, cp):
    bad = []
    for i, (x, y) in enumerate(zip(cc, cp)):
        ok = x["ids"] == y["ids"] and len(x["lp"]) == len(y["lp"]) and all(abs(a - b) <= tol for a, b in zip(x["lp"], y["lp"]))
        if ok and len(x["top"]) == len(y["top"]):
            for tx, ty in zip(x["top"], y["top"]):
                vx, vy = [v for v, _ in tx], [v for v, _ in ty]
                if len(vx) != len(vy) or any(abs(a - b) > tol for a, b in zip(vx, vy)):
                    ok = False; break
                kth = vy[-1] if vy else 0
                if {t for v, t in tx if abs(v - kth) > tol} != {t for v, t in ty if abs(v - kth) > tol}:
                    ok = False; break
        else:
            ok = False
        if ok and len(x.get("tid") or []) == len(y.get("tid") or []):
            for tx, ty in zip(x.get("tid") or [], y.get("tid") or []):
                if [t for _, t in tx] != [t for _, t in ty] or any(abs(a[0] - b[0]) > tol for a, b in zip(tx, ty)):
                    ok = False; break
        elif ok:
            ok = False
        if not ok:
            bad.append(i)
    if len(cc) != len(cp):
        bad.append("n")
    return bad, None


def cmp_ids_lp(cc, cp):
    bad = []; mx = 0.0
    for i, (x, y) in enumerate(zip(cc, cp)):
        ok = x["ids"] == y["ids"] and len(x["lp"]) == len(y["lp"])
        if ok:
            d = max([abs(a - b) for a, b in zip(x["lp"], y["lp"])] or [0.0]); mx = max(mx, d); ok = d <= tol
        if not ok:
            bad.append(i)
    if len(cc) != len(cp):
        bad.append("n")
    return bad, mx


CMP = {"logprob_topk": cmp_logprob_topk, "ids_lp": cmp_ids_lp}[G["correct_rule"]]
refp = os.path.join(TESTS, "ref_correct.json")
REF_COR = json.load(open(refp)) if os.path.isfile(refp) and os.path.getsize(refp) > 0 else None

checks = {}
cp = jl("cor_1_parent", "correct.json")
if smoke:
    if cp is None:
        checks["correct"] = {"ok": False, "detail": "the parent's correctness pass is missing"}
    else:
        d = f"parent correctness pass: {len(cp)} prompts"
        if REF_COR is not None:
            rb, rmx = CMP(cp, REF_COR)
            d += f"; vs the recorded reference pass: {len(cp) - len(rb)}/{len(cp)} identical (max logprob diff {rmx})"
        checks["correct"] = {"ok": True, "detail": d}
else:
    cnt_bad, ex, sdiff = [], [], set()
    for c, p in pairs:
        lc, lp = jl(c, "latency.json"), jl(p, "latency.json")
        if not (lc and lp):
            cnt_bad.append(c); ex.append((c, None)); continue
        if lc["out_tokens_per_rep"] != lp["out_tokens_per_rep"]:
            cnt_bad.append(c)
        ex.append((c, [int(a == b) for a, b in zip(lc["out_sha_per_rep"], lp["out_sha_per_rep"])]
                   + ([0] if len(lc["out_sha_per_rep"]) != len(lp["out_sha_per_rep"]) else [])))
        sdiff |= set(settings_diff(c, p))
    sdiff |= set(settings_diff("cor_2_cand", "cor_1_parent"))
    checks["counts"] = {"ok": not cnt_bad, "detail": f"runs with differing token counts: {cnt_bad}"}
    checks["settings"] = {"ok": not sdiff, "detail": f"differing ServerArgs: {sorted(sdiff)[:12]}"}
    exbad = [c for c, v in ex if v is None or not all(v)]
    checks["exact"] = {"ok": not exbad, "detail": f"per timed rep, 1 = digest equal to the paired parent's: {ex} "
                       f"({G.get('exact_note', '')})"}
    psha = [tuple(jl(p, "latency.json")["out_sha_per_rep"]) for _, p in pairs if jl(p, "latency.json")]
    info.append(f"parent digests identical across its 3 timed runs: {len(set(psha)) == 1}")
    cc = jl("cor_2_cand", "correct.json")
    if cc is None or cp is None:
        checks["correct"] = {"ok": False, "detail": "correctness pass missing"}
    else:
        bad, mx = CMP(cc, cp)
        d = f"{len(cp) - len(bad)}/{len(cp)} prompts equal to the parent's pass (max logprob diff {mx}); failing: {bad[:10]}"
        if bad and REF_COR is not None:
            rb, rmx = CMP(cc, REF_COR); pb, _ = CMP(cp, REF_COR)
            d += (f"; vs the recorded reference pass: candidate {len(cc) - len(rb)}/{len(cc)} equal (max diff {rmx}), "
                  f"this scoring's parent {len(cp) - len(pb)}/{len(cp)}")
            if not rb:
                bad = []
        checks["correct"] = {"ok": not bad, "detail": d}
    bc, bp = jl("cor_2_cand", "correct_batch.json"), jl("cor_1_parent", "correct_batch.json")
    if bc is not None or bp is not None:  # the batch part of the correctness pass (tasks whose bench writes it)
        if bc is None or bp is None:
            checks["correct_batch"] = {"ok": False, "detail": "batch correctness pass missing"}
        else:
            bb, _ = cmp_logprob_topk(bc, bp)
            checks["correct_batch"] = {"ok": not bb, "detail": f"{len(bp) - len(bb)}/{len(bp)} batched prompts equal to "
                                       f"the parent's (ids exact, logprobs and top-5 within {tol}); failing: {bb[:10]}"}


def markers(tag):
    jm, lat = jl(tag, "job_meta.json"), jl(tag, "latency.json")
    if not jm or not lat:
        return [], ["result files missing"]
    reps = len(lat.get("per_rep_s") or [])
    mk = jm.get("markers") or []
    if [(k, r) for k, r, _ in mk] != [(k, r) for r in range(reps) for k in ("start", "end", "mat")] or not reps:
        return [], [f"markers missing or out of order ({len(mk)} for {reps} reps)"]
    T = {(k, r): t for k, r, t in mk}; bad, gaps = [], []
    for r in range(reps):
        outer, inner = T["end", r] - T["start", r], lat["per_rep_s"][r]
        if not isinstance(inner, (int, float)) or abs(outer - inner) > max(0.02, 0.05 * inner):
            bad.append(f"rep {r}: verifier clock {outer:.3f} s, reported {inner}")
        gaps.append(T["mat", r] - T["end", r])
    return gaps, bad


if not smoke:
    pg, pbad, cbad = [], [], []
    for c, p in pairs:
        g, b = markers(p); pg += g; pbad += [f"{p} {x}" for x in b]
    lim = (max(pg) + max(0.05, 0.2 * max(pg))) if pg else None
    for c, p in pairs:
        g, b = markers(c); cbad += [f"{c} {x}" for x in b]
        cbad += [f"{c} rep {i}: outputs materialised {x:.3f} s after the rep ended (parents <= {max(pg):.3f} s)"
                 for i, x in enumerate(g) if lim is not None and x > lim]
    V_T = {"ok": not cbad and not pbad, "parent_ok": not pbad, "parent_max_mat_gap_s": round(max(pg), 4) if pg else None,
           "detail": "; ".join((pbad + cbad)[:6]) or "markers consistent with the verifier's clock"}
    info.append(f"timing cross-check: {V_T['detail']} (parent max end->mat {V_T['parent_max_mat_gap_s']} s)")
fails = [k for k, v in checks.items() if not v["ok"]]
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
V = {"speedup": S and round(S, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": (spread is not None and spread <= G["parent_spread_max"]) if not smoke else None,
     "checks": checks, "correctness_ok": not fails, "info": info, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1),
     "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "pinned": M.get("pinned"), "gpu_name": M.get("gpu_name"),
     "smoke": smoke, "timing": None if smoke else V_T}
if smoke:
    lp = jl("ab01_1_parent", "latency.json")
    V["smoke_parent_metric_s"] = lp and lp["metric_s"]
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail']}")
for x in info:
    print("[check]   " + x)
