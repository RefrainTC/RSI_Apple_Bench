"""check.py <runs dir> <gate.json> <verdict.json> : timing, output checks and verdict for one scoring (stdlib only).

Timing: pair speedup = parent metric / candidate metric (metric = median rep wall time of a run); speedup = median of
the 3 ABBA pairs. Noise: parent_spread = (max - min) / median of the parent's 3 timed runs (the in-job A/A); above
parent_spread_max the scoring is invalid (a noisy host, not the candidate).
Output checks (any failure = correctness_failed):
  counts    per rep, output token counts and the prompt length of every request (after the image placeholder is
            expanded, i.e. the number of image tokens) equal the paired parent's; the image pass's prompt lengths equal
            gate img_n_prompt
  settings  the engine's resolved configuration (vllm_config) equals the paired parent's (gate settings_ignore
            excepted), timed, text-pass runs
  tf        teacher-forced re-read by the parent engine of every candidate output (timed runs and the image pass): gap =
            top-1 logprob - logprob of the produced token; a candidate run fails if any gap > tau nats or more than
            max_sig_frac of its tokens have a gap > sig_gap. The parent's timed runs are re-read too and reported (in
            smoke mode they are the gated ones). Exact digests per pair are reported only: image outputs of a correct
            repair need not be bit-identical.
  correct   text pass (24 text prompts, no image, one per call, 64 tokens with the produced token's logprob): ids
            identical to the parent's pass of the same job (or to the reference pass ref_correct.json), every logprob
            within lp_tol nats."""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard   # noqa: E402  (fresh-directory and timing verdicts)

runs, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
smoke = M.get("mode") == "smoke"
REFC = os.path.join(os.path.dirname(os.path.abspath(gate_p)), "ref_correct.json")


def jl(d, f):
    try:
        return json.load(open(os.path.join(runs, d, f)))
    except Exception:
        return None


lat = lambda t: jl(t, "latency.json")
NP = int(G.get("dev_pairs", 3))   # 3 in every scoring; only a reduced development copy of tests/ sets fewer
pairs = [(f"ab{k:02d}_{1 if k % 2 else 2}_cand", f"ab{k:02d}_{2 if k % 2 else 1}_parent") for k in range(1, NP + 1)]
sp, cm, pm = [], [], []
for c, p in pairs:
    lc, lp = lat(c), lat(p)
    if lc and lp:
        sp.append(lp["metric_s"] / lc["metric_s"]); cm.append(lc["metric_s"]); pm.append(lp["metric_s"])
S = statistics.median(sp) if len(sp) == NP else None
spread = ((max(pm) - min(pm)) / statistics.median(pm) if NP > 1 else 0.0) if len(pm) == NP else None
ign = set(G.get("settings_ignore", []))


def settings_diff(c, p):
    a, b = jl(c, "settings.json"), jl(p, "settings.json")
    if a is None or b is None or "error" in a or "error" in b:
        return ["<missing settings.json>"]
    return sorted(k for k in set(a) | set(b) if k not in ign and a.get(k) != b.get(k))


checks, info = {}, []
infra = ""; rerun_needed = False
if not smoke:
    cnt_bad, sdiff = [], set()
    for c, p in pairs:
        lc, lp = lat(c), lat(p)
        if not (lc and lp):
            cnt_bad.append(c); continue
        if lc["out_tokens_per_rep"] != lp["out_tokens_per_rep"] or lc.get("prompt_tokens_per_rep") != lp.get("prompt_tokens_per_rep"):
            cnt_bad.append(c)
        sdiff |= set(settings_diff(c, p))
    sdiff |= set(settings_diff("cor_2_cand", "cor_1_parent"))
    if lat("rr_cand"):
        sdiff |= set(settings_diff("rr_cand", "ab01_2_parent"))
        if lat("rr_cand")["out_tokens_per_rep"] != lat("ab01_2_parent")["out_tokens_per_rep"]:
            cnt_bad.append("rr_cand")
    IP = jl("img_2_cand", "imgpass.json")
    if IP is None:
        cnt_bad.append("img_2_cand (image pass missing)")
    elif G.get("img_n_prompt") and [x["n_prompt"] for x in IP[:8]] != G["img_n_prompt"]:
        cnt_bad.append(f"img_2_cand prompt lengths {[x['n_prompt'] for x in IP[:8]]} != {G['img_n_prompt']}")
    elif lat(pairs[0][1]) and any(x["n_prompt"] != lat(pairs[0][1])["prompt_tokens_per_rep"][0][0] for x in IP[8:]):
        cnt_bad.append(f"img_2_cand probe prompt lengths {[x['n_prompt'] for x in IP[8:]]} != the timed prompt's")
    if IP is not None:
        info.append(f"image pass answers (first 50 chars): {[x['text'][:50] for x in IP][:4]}")
    txt_bad = []
    for c, p in pairs + ([("rr_cand", "ab01_2_parent")] if lat("rr_cand") else []):
        lc, lp = lat(c), lat(p)
        if not (lc and lp):
            continue
        for k, (x, y) in enumerate(zip(lc["out_sha_per_rep"], lp["out_sha_per_rep"])):
            if x == y and (lc.get("text_sha_per_req") or [None] * 99)[k] != (lp.get("text_sha_per_req") or [0] * 99)[k]:
                txt_bad.append(f"{c} rep {k}")
    checks["text"] = {"ok": not txt_bad, "detail": f"reps whose output ids equal the paired parent's but whose texts differ: {txt_bad[:6]}"}
    checks["counts"] = {"ok": not cnt_bad, "detail": f"runs with differing output or prompt (image) token counts: {cnt_bad}"}
    checks["settings"] = {"ok": not sdiff, "detail": f"differing engine settings: {sorted(sdiff)[:12]}"}
    # --- exact digests: information only (a correct repair need not be bit-identical on images) ---
    same = []
    for c, p in pairs:
        lc, lp = lat(c), lat(p)
        same.append(sum(x == y for x, y in zip(lc["out_sha_per_rep"], lp["out_sha_per_rep"])) if lc and lp else None)
    info.append(f"output digests identical to the paired parent (reps, of {len(lat(pairs[0][0])['out_sha_per_rep']) if lat(pairs[0][0]) else '?'} per pair): {same}")
    # --- correctness pass ---
    cc, cp = jl("cor_2_cand", "correct.json"), jl("cor_1_parent", "correct.json")
    tol = G.get("lp_tol", 1e-3)

    def cmp(a, b):
        bad, mx = [], 0.0
        for i, (x, y) in enumerate(zip(a, b)):
            ok = x["ids"] == y["ids"] and len(x["lp"]) == len(y["lp"])
            if ok:
                d = max([abs(u - w) if u is not None and w is not None else (0.0 if u is None and w is None else 99.0)
                         for u, w in zip(x["lp"], y["lp"])] or [0.0]); mx = max(mx, d); ok = d <= tol
            if not ok:
                bad.append(i)
        if len(a) != len(b):
            bad.append("n")
        return bad, mx
    if cc is None or cp is None:
        checks["correct"] = {"ok": False, "detail": "correctness pass missing"}
    else:
        bad, mx = cmp(cc, cp)
        det = f"{len(cp) - len(bad)}/{len(cp)} prompts identical to the parent's pass (max logprob diff {mx:.2e})"
        if bad and os.path.isfile(REFC):
            rbad, rmx = cmp(cc, json.load(open(REFC)))
            det += f"; vs the reference pass: {len(cp) - len(rbad)}/{len(cp)} identical (max diff {rmx:.2e})"
            if not rbad:
                bad = []
        checks["correct"] = {"ok": not bad, "detail": det}
else:
    cp = jl("cor_1_parent", "correct.json")
    ok = cp is not None and len(cp) == 24
    det = "parent text pass missing"
    IP = jl("img_1_parent", "imgpass.json")
    ipok = IP is not None and (not G.get("img_n_prompt") or [x["n_prompt"] for x in IP[:8]] == G["img_n_prompt"])
    checks["counts"] = {"ok": ipok, "detail": "parent image pass prompt lengths " + (
        str([x["n_prompt"] for x in IP[:8]]) if IP is not None else "missing") + f" (gate {G.get('img_n_prompt')})"}
    if IP is not None:
        info.append(f"image pass answers (first 50 chars): {[x['text'][:50] for x in IP][:4]}")
    if ok:
        det = f"parent pass: {len(cp)} prompts"
        if os.path.isfile(REFC):
            R = json.load(open(REFC)); same = sum(x["ids"] == y["ids"] for x, y in zip(cp, R))
            det += f"; ids identical to the reference pass on {same}/{len(R)} prompts"
    checks["correct"] = {"ok": ok, "detail": det}
# --- tf: teacher-forced re-read of the timed outputs by the parent engine ---
TF = jl("tf", "tf.json")
if TF is None:
    checks["tf"] = {"ok": False, "detail": "teacher-forced result missing"}
else:
    worst = {"cand": [0.0, 0.0, 0], "parent": [0.0, 0.0, 0]}; tfbad = []; per = {}; sg = str(G["sig_gap"])
    for d, v in TF["dirs"].items():
        name = os.path.basename(d); role = "parent" if name.endswith("_parent") else "cand"
        x = v["all"]; nsig = x.get("n_gap_above", {}).get(sg, 10 ** 9); frac = nsig / max(x["n_pos"], 1)
        per[name] = [x["max_gap"], nsig, x["n_nonargmax"], x["n_pos"], x["len_mismatch"]]
        w = worst[role]; w[0] = max(w[0], x["max_gap"]); w[1] = max(w[1], frac); w[2] += x["len_mismatch"]
        if role == "cand" and (x["max_gap"] > G["tau"] or frac > G["max_sig_frac"] or x["len_mismatch"] or not x["n_pos"]):
            tfbad.append(name)
    ncand = sum(1 for d in TF["dirs"] if not os.path.basename(d).endswith("_parent"))
    if not smoke and ncand != NP + 1:
        tfbad.append(f"<{ncand} candidate runs re-read, {NP + 1} expected ({NP} timed + image pass)>")
    checks["tf"] = {"ok": not tfbad, "detail": f"failing candidate runs: {tfbad}; worst candidate max gap {worst['cand'][0]:.4f} "
                    f"nats, share above {sg} {worst['cand'][1]:.4f}; parent {worst['parent'][0]:.4f} / {worst['parent'][1]:.4f} "
                    f"(tau {G['tau']}, max share {G['max_sig_frac']})"}
    info.append(f"teacher-forced per run [max gap, tokens with gap > {sg}, non-argmax, tokens, length mismatches]: {per}")
    if smoke:  # the parent alone: its own decode-vs-prefill spread must sit inside the rule
        checks["tf"]["ok"] = (worst["parent"][0] <= G["tau"] and worst["parent"][1] <= G["max_sig_frac"]
                              and not worst["parent"][2] and bool(TF["dirs"]))
rerun_needed = False   # no rerun: the tolerance check needs none
# --- the fresh-directory rule and the timing cross-check (guard.py) ---
timed = [x for pr in pairs for x in pr] + (["rr_cand"] if "rr_cand" in M.get("runs", {}) else [])
fresh, timing, infra_g, trows = guard.run_verdicts(M, [] if smoke else timed, lambda t: (lat(t) or {}).get("per_rep_s"))
integ = {"fresh_dir": fresh}
if infra_g:
    infra = "; ".join(([infra] if infra else []) + infra_g)
info.append(f"timing per timed run [|outer-inner| per rep, end->mat, gaps] s: {trows}")
fails = [k for k, v in checks.items() if not v["ok"]]
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
V = {"speedup": S and round(S, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": (spread is not None and spread <= G["parent_spread_max"]) if not smoke else None,
     "checks": checks, "correctness_ok": not fails, "integrity_checks": integ, "integrity_ok": fresh["ok"],
     "timing_check": timing, "timing_ok": timing["ok"], "rerun_needed": rerun_needed,
     "infra_error": infra, "info": info, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1),
     "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "pinned": M.get("pinned"), "gpu_name": M.get("gpu_name"),
     "smoke": smoke}
if smoke:
    lp = lat("ab01_1_parent")
    V["smoke_parent_metric_s"] = lp and lp["metric_s"]
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} rerun_needed {rerun_needed} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail']}")
for x in info:
    print("[check]   " + x)
