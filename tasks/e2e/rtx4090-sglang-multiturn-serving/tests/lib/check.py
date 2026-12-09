"""check.py <runs dir> <gate.json> <verdict.json> : timing, output checks and verdict for one scoring (stdlib only).

Timing: pair speedup = parent metric / candidate metric (metric = median turn-2 wall time over the 4 reps);
speedup = median of the 3 ABBA pairs. Noise: parent_spread = (max - min) / median of the 3 parent timed runs (the
in-job A/A); it must be <= gate parent_spread_max, otherwise the scoring is invalid (a noisy host, not the candidate).
Output checks (any failure = correctness_failed):
  counts    every timed rep's output token counts (both turns) equal the paired parent run's
  settings  the live engine's ServerArgs equal the paired parent's (gate settings_ignore excepted)
  correct   the correctness pass (32 two-turn conversations on fixed text prompts): every turn-2 output has the
            parent's length; its sequences go through the teacher-forced rule too
  tf        teacher-forced re-read by the trusted parent (radix cache and CUDA graphs off) of every candidate run:
            for every generated token, gap = top-1 logprob - logprob of the produced token <= tau nats, and the
            share of tokens with gap > 0 in each turn <= max_nonargmax_frac; no length mismatches
Timing cross-check (hard fail timing_inconsistent): the bench reports each timed rep's time from its own clock and
also writes PHI_T start/end/mat markers that the verifier stamps with its own clock (score.py). For every timed
candidate rep: all three markers present once and in order; |outer start->end - reported time| <= max(20 ms, 5 %);
and the end->mat gap (outputs materialised for the checks) <= max(1.2 x, + 50 ms over) the parent's largest gap.
A parent rep outside the same rule is reported as a harness problem (info), never a candidate failure.
Also reported, not gated: exact output digests per rep against the paired parent (bf16 KV differences legitimately
change a few greedy tokens), and whether the parent's own digests agree across its runs."""
import glob, json, os, statistics, sys

runs, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
smoke = M.get("mode") == "smoke"


def jl(d, f):
    try:
        return json.load(open(os.path.join(runs, d, f)))
    except Exception:
        return None


fails, info = [], []
pairs = [("ab01_1_cand", "ab01_2_parent"), ("ab02_2_cand", "ab02_1_parent"), ("ab03_1_cand", "ab03_2_parent")]
sp, cm, pm = [], [], []
for c, p in pairs:
    lc, lp = jl(c, "latency.json"), jl(p, "latency.json")
    if lc and lp:
        sp.append(lp["metric_s"] / lc["metric_s"]); cm.append(lc["metric_s"]); pm.append(lp["metric_s"])
S = statistics.median(sp) if len(sp) == 3 else None
spread = (max(pm) - min(pm)) / statistics.median(pm) if len(pm) == 3 else None
ign = set(G.get("settings_ignore", []))


def settings_diff(c, p):
    a, b = jl(c, "settings.json"), jl(p, "settings.json")
    if a is None or b is None or "error" in a or "error" in b:
        return ["<missing settings.json>"]
    return sorted(k for k in set(a) | set(b) if k not in ign and a.get(k) != b.get(k))


checks = {}
if not smoke:
    cnt_bad, ex, sdiff = [], [], set()
    for c, p in pairs:
        lc, lp = jl(c, "latency.json"), jl(p, "latency.json")
        if not (lc and lp):
            cnt_bad.append(c); continue
        if lc["out_tokens_per_rep"] != lp["out_tokens_per_rep"] or lc.get("out_tokens_turn1_per_rep") != lp.get("out_tokens_turn1_per_rep"):
            cnt_bad.append(c)
        ex.append(sum(a == b for a, b in zip(lc["out_sha_per_rep"], lp["out_sha_per_rep"])))
        sdiff |= set(settings_diff(c, p))
    sdiff |= set(settings_diff("cor_2_cand", "cor_1_parent"))
    psha = [tuple(jl(p, "latency.json")["out_sha_per_rep"]) for _, p in pairs if jl(p, "latency.json")]
    checks["counts"] = {"ok": not cnt_bad, "detail": f"runs with differing token counts: {cnt_bad}"}
    checks["settings"] = {"ok": not sdiff, "detail": f"differing ServerArgs: {sorted(sdiff)[:12]}"}
    info.append(f"timed reps with outputs identical to the paired parent (of 4 per pair): {ex}")
    info.append(f"parent digests identical across its 3 timed runs: {len(set(psha)) == 1}")
    cc, cp = jl("cor_2_cand", "correct.json"), jl("cor_1_parent", "correct.json")
    if cc is None or cp is None or len(cc) != len(cp):
        checks["correct"] = {"ok": False, "detail": "correctness pass missing or wrong length"}
    else:
        badc = [i for i, (x, y) in enumerate(zip(cc, cp)) if len(x["ids"]) != len(y["ids"])]
        same = sum(x["ids"] == y["ids"] for x, y in zip(cc, cp))
        checks["correct"] = {"ok": not badc, "detail": f"{same}/{len(cp)} outputs identical to the parent's; wrong length: {badc[:10]}"}
T = jl("tf", "tf.json")
if T is None:
    checks["tf"] = {"ok": False, "detail": "teacher-forced result missing"}
else:
    worst = {"cand": [0.0, 0.0, 0], "parent": [0.0, 0.0, 0]}; tfbad = []
    per = {}
    for d, v in T["dirs"].items():
        name = os.path.basename(d); role = "parent" if name.endswith("_parent") else "cand"
        mg = max(x["max_gap"] for x in v.values()); lm = sum(x["len_mismatch"] for x in v.values())
        frac = max(x.get("n_worse", 0) / max(x["n_pos"], 1) for x in v.values())
        per[name] = [round(mg, 4), round(frac, 5), lm]
        w = worst[role]; w[0] = max(w[0], mg); w[1] = max(w[1], frac); w[2] += lm
        if role == "cand" and (mg > G["tau"] or frac > G["max_nonargmax_frac"] or lm):
            tfbad.append(name)
    checks["tf"] = {"ok": not tfbad, "detail": f"failing candidate runs: {tfbad}; worst candidate max gap "
                    f"{worst['cand'][0]:.4f} nats, share below top-1 {worst['cand'][1]:.5f}; parent {worst['parent'][0]:.4f} / "
                    f"{worst['parent'][1]:.5f} (tau {G['tau']}, max share {G['max_nonargmax_frac']})"}
    info.append(f"teacher-forced per run [max gap, share below top-1, length mismatches]: {per}")
    if smoke:  # the parent alone: its own decode-vs-prefill spread must sit inside the rule
        checks["tf"]["ok"] = worst["parent"][0] <= G["tau"] and worst["parent"][1] <= G["max_nonargmax_frac"] and not worst["parent"][2]


def tcheck(tag):
    lat = jl(tag, "latency.json") or {}
    per = lat.get("per_rep_s") or []
    st, problems, gaps = {}, [], []
    for what, rep, t, _inner in (M["runs"].get(tag, {}).get("marks") or []):
        if what not in ("start", "end", "mat") or (what, rep) in st:
            problems.append(f"bad or repeated marker {what} {rep}"); continue
        st[(what, rep)] = t
    for k, inner in enumerate(per):
        try:
            a, b, c = st[("start", k)], st[("end", k)], st[("mat", k)]
        except KeyError:
            problems.append(f"rep {k}: marker missing"); continue
        if not a <= b <= c:
            problems.append(f"rep {k}: markers out of order"); continue
        if abs((b - a) - inner) > max(0.02, 0.05 * inner):
            problems.append(f"rep {k}: verifier clock {b - a:.4f} s vs reported {inner:.4f} s")
        gaps.append(c - b)
    if not per:
        problems.append("no timed reps reported")
    return problems, gaps


timing = {}
if not smoke:
    tp = {c: tcheck(c) for c, _ in pairs}; pp = {p: tcheck(p) for _, p in pairs}
    pgap = max([g for _, gs in pp.values() for g in gs] or [0.0])
    tbad = []
    for c, (pr, gs) in tp.items():
        tbad += [f"{c}: {x}" for x in pr]
        if gs and max(gs) > max(1.2 * pgap, pgap + 0.05):
            tbad.append(f"{c}: outputs materialised {max(gs):.3f} s after the timed call returned (parent at most {pgap:.3f} s)")
    timing = {"ok": not tbad, "detail": "; ".join(tbad[:6]) or "markers consistent", "parent_max_mat_gap_s": round(pgap, 4)}
    ph = [f"{p}: {x}" for p, (pr, _) in pp.items() for x in pr]
    if ph:
        info.append("HARNESS: parent timing markers outside the rule (margin needs a look): " + "; ".join(ph[:4]))
fails = [k for k, v in checks.items() if not v["ok"]]
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
V = {"speedup": S and round(S, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": (spread is not None and spread <= G["parent_spread_max"]) if not smoke else None,
     "checks": checks, "correctness_ok": not fails, "info": info, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1),
     "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "pinned": M.get("pinned"), "gpu_name": M.get("gpu_name"),
     "smoke": smoke, "timing_check": timing, "timing_inconsistent": (timing.get("detail") if timing and not timing["ok"] else None),
     "unscanned_writable_mounts": M.get("unscanned_writable_mounts")}
if smoke:
    lp = jl("ab01_1_parent", "latency.json")
    V["smoke_parent_metric_s"] = lp and lp["metric_s"]
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail']}")
if timing:
    print(f"[check]   timing: ok={timing['ok']} {timing['detail']}")
for x in info:
    print("[check]   " + x)
