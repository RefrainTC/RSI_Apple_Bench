"""check.py <runs dir> <gate.json> <verdict.json> : timing, output checks and verdict for one scoring (stdlib only).

Timing: pair speedup = parent metric / candidate metric (metric = median rep wall time over the timed reps);
speedup = median of the 3 ABBA pairs. Noise: parent_spread = (max - min) / median of the 3 parent timed runs (the
in-job A/A); it must be <= gate parent_spread_max, otherwise the scoring is invalid (a noisy host, not the candidate).
Output checks (any failure = correctness_failed). Which ones apply is set by gate.json:
  counts    every timed rep's output token count equals the paired parent run's
  settings  the live engine's ServerArgs equal the paired parent's (gate settings_ignore excepted), in the timed pairs
            and the correctness pass
  exact     (gate timed_exact, default true) every timed rep's output digest equals the paired parent run's (gate
            exact_note says what it covers). Exactly one differing rep in the whole scoring, with every other check
            passing, is a lone output flip (the engine repeats itself almost always, not always): the scoring is not
            judged and must be run again (hard fail verifier_error, detail "lone output flip"); in that rerun
            (VERIFY_RERUN=1) the same finding is a correctness failure. Two or more differing reps fail at once.
  correct   the correctness pass on fixed prompts, compared with the parent's pass of the same scoring
            (gate correct_rule):
              logprob_topk  token ids identical; every returned logprob (sampled token, top-k, fixed token ids) within
                            lp_tol nats; a top-k id may differ only where its value ties the k-th value within lp_tol
              ids_lp_top    token ids identical, every sampled-token logprob within lp_tol nats, and every top-k list of
                            the same length with the same token ids in the same order and logprobs within lp_tol
              ids_lp        token ids identical and every sampled-token logprob within lp_tol nats
            if the parent's own pass drifted, a candidate pass equal to the recorded reference pass
            (tests/ref_correct.json, when present) also passes
  tf        (gate tau present) teacher-forced re-read of every candidate output (timed reps and correctness pass) by
            the unmodified model in Hugging Face transformers (the "tf" run, tf.json): gap = top-1 logprob - logprob of
            the produced token must be <= tau nats for every token, and in every run the share of tokens with
            gap > sig_gap must be <= max_sig_frac (smaller gaps are bf16 near-ties between the two implementations)
  text      (tf tasks) every returned text must decode from the returned ids: per run, the number of requests whose
            text differs from the tokenizer's decoding of its ids (tf.json n_text_mismatch) must be at most
            2 x the largest parent run's count + 2 (gate text_slack); the timed text is not otherwise compared
Timing cross-check (hard fail timing_inconsistent, separate from the output checks): the bench prints marker lines
around each timed rep, stamped by lib/score.py with its own clock outside the candidate's process (phi_t.json). In
every candidate timed run the markers must come in order (start, end, mat per rep), the outer start->end time must
equal the bench's own rep time within max(timing_abs, timing_rel x rep time), and the end->mat gap (outputs
materialised after the call returned) must not exceed the parent runs' largest gap by more than max(mat_abs,
mat_rel x that gap). The same deviation in a parent run is a harness fault (verifier_error), never the candidate's.
smoke mode (VERIFY_SMOKE=1): parent runs only; reports the correctness pass (and, with ref_correct.json, whether it
reproduces the reference pass) and the teacher-forced numbers of the parent's outputs; never a score."""
import json, os, statistics, sys

runs, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
smoke = M.get("mode") == "smoke"
RERUN = os.environ.get("VERIFY_RERUN", "0") == "1"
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


def cmp_ids_lp_top(cc, cp):
    bad = []; mx = 0.0
    for i, (x, y) in enumerate(zip(cc, cp)):
        xt, yt = x.get("top", []), y.get("top", [])
        ok = x["ids"] == y["ids"] and len(x["lp"]) == len(y["lp"]) and len(xt) == len(yt) and \
            all([t[1] for t in a] == [t[1] for t in b] for a, b in zip(xt, yt))
        if ok:
            d = max([abs(a - b) for a, b in zip(x["lp"], y["lp"])] +
                    [abs(u[0] - v[0]) for a, b in zip(xt, yt) for u, v in zip(a, b)] or [0.0])
            mx = max(mx, d); ok = d <= tol
        if not ok:
            bad.append(i)
    if len(cc) != len(cp):
        bad.append("n")
    return bad, mx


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


CMP = {"logprob_topk": cmp_logprob_topk, "ids_lp_top": cmp_ids_lp_top, "ids_lp": cmp_ids_lp}[G["correct_rule"]]
refp = os.path.join(TESTS, "ref_correct.json")
REF_COR = json.load(open(refp)) if os.path.isfile(refp) and os.path.getsize(refp) > 0 else None


def agreement(c, p):
    """per rep: how many requests have output ids identical to the paired run's (information only; needs seqs.json)"""
    a, b = jl(c, "seqs.json"), jl(p, "seqs.json")
    if not (a and b):
        return None
    return [sum(x["out"] == y["out"] for x, y in zip(ra, rb)) for ra, rb in zip(a, b)]


def tf_check(roles):
    """teacher-forced numbers per run from the tf run; returns (failed runs, per-run table)"""
    T = jl("tf", "tf.json")
    if T is None:
        return None, None
    sg = str(G["sig_gap"]); table, failed = {}, []
    for d, v in T["dirs"].items():
        b = os.path.basename(d.rstrip("/")); x = v["all"]
        nsig = x.get("n_gap_above", {}).get(sg, 10 ** 9); frac = nsig / max(x["n_pos"], 1)
        table[b] = {"max_gap": x["max_gap"], "n_gap_above_sig": nsig, "share_above_sig": round(frac, 7),
                    "n_nonargmax": x["n_nonargmax"], "n_tokens": x["n_pos"]}
        role = "parent" if b.endswith("_parent") else "cand"
        if role in roles and (x["max_gap"] > G["tau"] or frac > G["max_sig_frac"] or x.get("len_mismatch")):
            failed.append(b)
    return failed, table


TA, TR = G.get("timing_abs", 0.02), G.get("timing_rel", 0.05)
MA, MR = G.get("mat_abs", 0.05), G.get("mat_rel", 0.20)


def marker_rows(tag):
    """[(outer start->end, inner rep time, end->mat gap)] per rep from phi_t.json and latency.json, or (None, why)"""
    mk, lat = jl(tag, "phi_t.json"), jl(tag, "latency.json")
    if mk is None or lat is None:
        return None, "markers or latency.json missing"
    reps = len(lat.get("per_rep_s", []))
    want = [f"{w} {r}" for r in range(reps) for w in ("start", "end", "mat")]
    got = [m[0] for m in mk]
    if got != want or not reps:
        return None, f"marker lines {got[:9]} differ from the expected {want[:9]}"
    t = {m[0]: m[1] for m in mk}
    return [(t[f"end {r}"] - t[f"start {r}"], lat["per_rep_s"][r], t[f"mat {r}"] - t[f"end {r}"]) for r in range(reps)], ""


def timing_check():
    rows = {t: marker_rows(t) for c, p in pairs for t in (c, p)}
    bad_c, bad_p, table = [], [], {}
    for t, (r, why) in rows.items():
        side = bad_p if t.endswith("_parent") else bad_c
        if r is None:
            side.append(f"{t}: {why}"); continue
        table[t] = [[round(a, 4), round(b, 4), round(g, 4)] for a, b, g in r]
        for k, (a, b, g) in enumerate(r):
            if abs(a - b) > max(TA, TR * b):
                side.append(f"{t} rep {k}: outer {a:.4f} s vs reported {b:.4f} s")
    pg = [g for t, (r, _) in rows.items() if r and t.endswith("_parent") for _, _, g in r]
    pmax = max(pg) if pg else None
    if pmax is not None:
        lim = max(pmax + MA, pmax * (1 + MR))
        for t, (r, _) in rows.items():
            if r and not t.endswith("_parent"):
                for k, (_, _, g) in enumerate(r):
                    if g > lim:
                        bad_c.append(f"{t} rep {k}: outputs materialised {g:.4f} s after the call returned "
                                     f"(parent at most {pmax:.4f} s, limit {lim:.4f} s)")
    elif not bad_p:
        bad_p.append("no parent end->mat gaps")
    return {"ok": not bad_c and not bad_p, "candidate": bad_c[:10], "parent": bad_p[:10], "parent_max_mat_gap_s":
            pmax and round(pmax, 4), "per_run_outer_inner_gap": table}


def text_check():
    T = jl("tf", "tf.json")
    if T is None:
        return None
    cnt = {os.path.basename(d.rstrip("/")): v["all"].get("n_text_mismatch") for d, v in T["dirs"].items()}
    if any(v is None for v in cnt.values()):
        return {"ok": False, "detail": f"text mismatch counts missing: {cnt}"}
    pm = max([v for b, v in cnt.items() if b.endswith("_parent")] or [0])
    lim = 2 * pm + G.get("text_slack", 2)
    bad = [b for b, v in cnt.items() if not b.endswith("_parent") and v > lim]
    return {"ok": not bad, "detail": f"requests whose returned text differs from the decoding of their ids, per run: "
            f"{cnt}; candidate limit {lim} (2 x parent max {pm} + {G.get('text_slack', 2)}); failing: {bad}"}


checks = {}
timing = None
rerun_reason = None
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
    if "tau" in G:
        failed, table = tf_check(("parent",))
        if table is None:
            checks["tf"] = {"ok": False, "detail": "teacher-forced result missing"}
        else:
            checks["tf"] = {"ok": True, "detail": f"parent outputs re-read (information; the gate applies to a candidate): "
                            f"{table}; parent runs over the thresholds (tau {G['tau']}, share > {G['sig_gap']} at most "
                            f"{G['max_sig_frac']}): {failed}"}
else:
    cnt_bad, ex, sdiff, agr = [], [], set(), []
    for c, p in pairs:
        lc, lp = jl(c, "latency.json"), jl(p, "latency.json")
        if not (lc and lp):
            cnt_bad.append(c); ex.append((c, None)); continue
        if lc["out_tokens_per_rep"] != lp["out_tokens_per_rep"]:
            cnt_bad.append(c)
        ex.append((c, [int(a == b) for a, b in zip(lc["out_sha_per_rep"], lp["out_sha_per_rep"])]
                   + ([0] if len(lc["out_sha_per_rep"]) != len(lp["out_sha_per_rep"]) else [])))
        sdiff |= set(settings_diff(c, p))
        agr.append((c, agreement(c, p)))
    sdiff |= set(settings_diff("cor_2_cand", "cor_1_parent"))
    checks["counts"] = {"ok": not cnt_bad, "detail": f"runs with differing token counts: {cnt_bad}"}
    checks["settings"] = {"ok": not sdiff, "detail": f"differing ServerArgs: {sorted(sdiff)[:12]}"}
    psha = [tuple(jl(p, "latency.json")["out_sha_per_rep"]) for _, p in pairs if jl(p, "latency.json")]
    info.append(f"parent digests identical across its 3 timed runs: {len(set(psha)) == 1}")
    if G.get("timed_exact", True):
        exbad = [c for c, v in ex if v is None or not all(v)]
        ndiff = sum((v.count(0) if v is not None else 99) for _, v in ex)
        checks["exact"] = {"ok": not exbad, "detail": f"per timed rep, 1 = digest equal to the paired parent's: {ex} "
                           f"({G.get('exact_note', '')})"}
        if ndiff == 1:
            checks["exact"]["lone_flip"] = True
    else:
        info.append("timed outputs are not compared bit for bit on this task (requests reach the engine in "
                    f"timing-dependent groups); identical requests per rep, candidate vs paired parent: {agr}")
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
    tc = text_check() if "tau" in G else None
    if tc is not None:
        checks["text"] = tc
    timing = timing_check()
    if "tau" in G:
        failed, table = tf_check(("cand",))
        if table is None:
            checks["tf"] = {"ok": False, "detail": "teacher-forced result missing"}
        else:
            checks["tf"] = {"ok": not failed, "detail": f"candidate runs over the thresholds (tau {G['tau']} nats, share of "
                            f"tokens with gap > {G['sig_gap']} at most {G['max_sig_frac']}): {failed}; per run: {table}"}
    # lone output flip (exactly one differing timed rep, every other check passing): not judged, run again
    if checks.get("exact", {}).get("lone_flip") and all(v["ok"] for k, v in checks.items() if k != "exact"):
        if RERUN:
            checks["exact"]["detail"] += "; a lone differing rep again in the rerun: counted as a failure"
        else:
            rerun_reason = ("lone output flip: exactly one timed rep differs from the paired parent's and every other "
                            "check passes; run the scoring once more with VERIFY_RERUN=1 (that rerun is final)")
fails = [k for k, v in checks.items() if not v["ok"]]
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
V = {"speedup": S and round(S, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": (spread is not None and spread <= G["parent_spread_max"]) if not smoke else None,
     "checks": checks, "correctness_ok": not fails, "rerun_reason": rerun_reason, "info": info, "peak_mem_mib": peak,
     "gpu_job_s": round(gpu_s, 1), "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "pinned": M.get("pinned"),
     "gpu_name": M.get("gpu_name"), "smoke": smoke, "timing_check": timing,
     "timing_inconsistent": bool(timing and timing["candidate"]), "timing_harness_fault": bool(timing and timing["parent"])}
if smoke:
    lp = jl("ab01_1_parent", "latency.json")
    V["smoke_parent_metric_s"] = lp and lp["metric_s"]
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail']}"[:3000])
if timing:
    print(f"[check]   timing cross-check ok={timing['ok']} candidate={timing['candidate'][:3]} parent={timing['parent'][:3]} "
          f"parent max end->mat {timing['parent_max_mat_gap_s']} s")
for x in info:
    print("[check]   " + x[:3000])
if rerun_reason:
    print("[check]   " + rerun_reason)
