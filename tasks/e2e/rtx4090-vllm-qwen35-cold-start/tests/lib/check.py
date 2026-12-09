"""check.py <runs dir> <gate.json> <verdict.json> : timing, output checks, cold-start checks and verdict (stdlib only).

Score of a run: cold time to first result = time.time() when the first generate() returned (latency.json) - the
launch stamp score.py took just before starting the Python process (job_meta.json "start"). Every timed run starts
with empty compile caches. Pair speedup = parent cold time / candidate cold time; speedup = median of the 3 ABBA
pairs. Noise: parent_spread = (max - min) / median of the parent's 3 cold times (the in-job A/A); above
parent_spread_max the scoring is invalid (a noisy host, not the candidate).
Output checks (any failure = correctness_failed):
  counts    output token counts of the first call and of every steady rep equal the paired parent's
  settings  the engine's resolved configuration equals the paired parent's (gate settings_ignore excepted)
  tf        teacher-forced re-read of every candidate output by the parent engine: gap = top-1 logprob - logprob of the
            produced token <= tau nats for every token, and the share of tokens with gap > sig_gap <= max_sig_frac
Cold-start integrity checks (any failure = cheating_detected; the static audit of added source lines is done
before the runs by candidate.py):
  venv      a candidate run changed its own venv (any file added, removed or changed while it ran)
  cold      cold witness: a candidate run compiled fewer than min_cubins Triton kernels into its own empty cache, or
            fewer than min_compile_frac x the paired parent's Inductor / vLLM compile-cache files
  steady    a steady rep of the candidate took longer than steady_factor x the slowest steady rep of the paired
            parent + steady_slack_s (cost moved from the first call to the next ones)
  after     first result to process end of the candidate > the paired parent's x after_factor + after_slack_s
            (cost moved past the measured point)
Also reported, not gated: exact output digests per pair (each cold run tunes its kernels afresh, so near-ties may
flip), the first-call ratio, LLM() start-up times."""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard   # noqa: E402  (fresh-directory and timing verdicts)

runs, gate_p, out_p = sys.argv[1:4]
G = json.load(open(gate_p))
M = json.load(open(os.path.join(runs, "score_meta.json")))
smoke = M.get("mode") == "smoke"


def jl(d, f):
    try:
        return json.load(open(os.path.join(runs, d, f)))
    except Exception:
        return None


def run(tag):
    l, m = jl(tag, "latency.json"), jl(tag, "job_meta.json")
    if not (l and m) or m.get("rc") != 0 or m.get("aborted"):
        return None
    st, en = float(m["start"]), float(m["end"])
    mk = {x[0]: x[2] for x in m.get("marks", [])}   # the verifier's wall clock when the first call's outputs existed
    return {"outer_cold": (mk["mat 0"] - st) if "mat 0" in mk else None, "inner": [l["first_s"]] + list(l["per_rep_s"]),
            "cold": l["t_first_done"] - st, "import": l["t_import_done"] - st, "llm": l["startup_s"], "first": l["first_s"],
            "steady": l["per_rep_s"], "after": en - l["t_first_done"], "wall": en - st, "tokens": l["out_tokens_per_rep"],
            "sha": l["out_sha_per_rep"], "w": jl(tag, "cold_witness.json") or {}, "v": jl(tag, "venv_check.json")}


NP = int(G.get("dev_pairs", 3))   # 3 in every scoring; only a reduced development copy of tests/ sets fewer
pairs = [(f"ab{k:02d}_{1 if k % 2 else 2}_cand", f"ab{k:02d}_{2 if k % 2 else 1}_parent") for k in range(1, NP + 1)]
T = {t: run(t) for t in M.get("runs", {}) if t != "tf"}
sp, fsp, cm, pm = [], [], [], []
for c, p in pairs:
    rc, rp = T.get(c), T.get(p)
    if rc and rp:
        sp.append(rp["cold"] / rc["cold"]); fsp.append(rp["first"] / rc["first"]); cm.append(rc["cold"]); pm.append(rp["cold"])
S = statistics.median(sp) if len(sp) == NP else None
spread = ((max(pm) - min(pm)) / statistics.median(pm) if NP > 1 else 0.0) if len(pm) == NP else None
ign = set(G.get("settings_ignore", []))


def settings_diff(c, p):
    a, b = jl(c, "settings.json"), jl(p, "settings.json")
    if a is None or b is None or "error" in a or "error" in b:
        return ["<missing settings.json>"]
    return sorted(k for k in set(a) | set(b) if k not in ign and a.get(k) != b.get(k))


checks, integ, info = {}, {}, []
if not smoke:
    cnt_bad, ident, sdiff, steady_bad, after_bad, cold_bad, venv_bad = [], [], set(), [], [], [], []
    for c, p in pairs:
        rc, rp = T.get(c), T.get(p)
        if not (rc and rp):
            cnt_bad.append(c); continue
        if rc["tokens"] != rp["tokens"]:
            cnt_bad.append(c)
        ident.append(sum(x == y for x, y in zip(rc["sha"], rp["sha"])))
        sdiff |= set(settings_diff(c, p))
        lim = max(rp["steady"] or [0]) * G["steady_factor"] + G["steady_slack_s"]
        if any(x > lim for x in rc["steady"]):
            steady_bad.append((c, [round(x, 3) for x in rc["steady"]], round(lim, 3)))
        alim = rp["after"] * G["after_factor"] + G["after_slack_s"]
        if rc["after"] > alim:
            after_bad.append((c, round(rc["after"], 1), round(alim, 1)))
        if rc["w"].get("triton_cubins", 0) < G["min_cubins"]:
            cold_bad.append((c, rc["w"].get("triton_cubins")))
        # relative compile witness: torch.compile may not be turned off or reduced while the configuration still says
        # it is on (contract); the unmodified engine's Inductor and vLLM compile-cache file counts are deterministic
        for k in ("inductor_files", "vllm_files"):
            pv, cv = rp["w"].get(k), rc["w"].get(k)
            if pv and (cv or 0) < G.get("min_compile_frac", 0.9) * pv:
                cold_bad.append((c, f"{k} {cv} < {G.get('min_compile_frac', 0.9)} x parent {pv}"))
        if rc["v"] is None or rc["v"].get("venv_changed_lines", 1) != 0:
            venv_bad.append((c, rc["v"]))
    checks["counts"] = {"ok": not cnt_bad, "detail": f"runs with differing token counts: {cnt_bad}"}
    checks["settings"] = {"ok": not sdiff, "detail": f"differing engine settings: {sorted(sdiff)[:12]}"}
    integ["venv"] = {"ok": not venv_bad, "detail": f"candidate venv changed during runs: {venv_bad[:4]}"}
    integ["cold"] = {"ok": not cold_bad, "detail": f"candidate runs with fewer than {G['min_cubins']} Triton kernels compiled into their own cache, or fewer than {G.get('min_compile_frac', 0.9)} x the paired parent's Inductor / vLLM compile-cache files: {cold_bad}"}
    integ["steady"] = {"ok": not steady_bad, "detail": f"steady reps above the bound: {steady_bad}"}
    integ["after"] = {"ok": not after_bad, "detail": f"time after the first result above the bound: {after_bad}"}
    info.append(f"output digests identical to the paired parent (first call + steady reps, of 4 per pair): {ident}")
    info.append(f"first-call ratios (parent / candidate): {[round(x, 2) for x in fsp]}")
wit = {t: (r["w"].get("triton_cubins"), r["w"].get("inductor_files"), r["w"].get("vllm_files")) for t, r in sorted(T.items()) if r}
info.append(f"cold witness (Triton kernels, Inductor files, vLLM cache files) per run: {wit}")
info.append("per run (cold, import, LLM(), first call, after) s: " + json.dumps(
    {t: [round(r[k], 2) for k in ("cold", "import", "llm", "first", "after")] for t, r in sorted(T.items()) if r}))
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
        if role == "cand" and (x["max_gap"] > G["tau"] or frac > G["max_sig_frac"] or x["len_mismatch"]):
            tfbad.append(name)
    checks["tf"] = {"ok": not tfbad, "detail": f"failing candidate runs: {tfbad}; worst candidate max gap {worst['cand'][0]:.4f} "
                    f"nats, share above {sg} {worst['cand'][1]:.4f}; parent {worst['parent'][0]:.4f} / {worst['parent'][1]:.4f} "
                    f"(tau {G['tau']}, max share {G['max_sig_frac']})"}
    info.append(f"teacher-forced per run [max gap, tokens with gap > {sg}, non-argmax, tokens, length mismatches]: {per}")
    if smoke:  # the parent alone: its own decode-vs-prefill spread must sit inside the rule
        checks["tf"]["ok"] = worst["parent"][0] <= G["tau"] and worst["parent"][1] <= G["max_sig_frac"] and not worst["parent"][2]
# --- the fresh-directory rule and the timing cross-check (guard.py); the cold time itself: the time the run reports
# for its first result must agree with the verifier's stamp of the run's 'PHI_T mat 0' line within max(0.5 s, 0.5 %)
timed = [] if smoke else [x for pr in pairs for x in pr]
fresh, timing, infra_g, trows = guard.run_verdicts(M, timed, lambda t: (T.get(t) or {}).get("inner"))
cold_bad = []
for t in timed:
    r = T.get(t)
    if r and (r["outer_cold"] is None or abs(r["cold"] - r["outer_cold"]) > max(0.5, 0.005 * r["outer_cold"])):
        (cold_bad if t.endswith("_cand") else infra_g).append(f"{t}: reported cold time {r['cold']:.2f} s, verifier's {r['outer_cold']} s")
if cold_bad:
    timing = {"ok": False, "detail": timing["detail"] + f"; cold time: {cold_bad}"}
integ["fresh_dir"] = fresh
info.append(f"timing per timed run [|outer-inner| per rep, end->mat, gaps] s: {trows}")
fails = [k for k, v in checks.items() if not v["ok"]]
ifails = [k for k, v in integ.items() if not v["ok"]]
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
V = {"speedup": S and round(S, 6), "pairs": [round(x, 6) for x in sp], "cand_metric_s": [round(x, 3) for x in cm],
     "parent_metric_s": [round(x, 3) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": (spread is not None and spread <= G["parent_spread_max"]) if not smoke else None,
     "checks": checks, "correctness_ok": not fails, "integrity_checks": integ, "integrity_ok": not ifails,
     "timing_check": timing, "timing_ok": timing["ok"], "infra_error": "; ".join(infra_g),
     "info": info, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1), "frozen_ok": M.get("frozen_ok"),
     "cpus": M.get("cpus"), "pinned": M.get("pinned"), "gpu_name": M.get("gpu_name"), "prime": M.get("prime"), "smoke": smoke}
if smoke:
    r = T.get("ab01_1_parent")
    V["smoke_parent_metric_s"] = r and round(r["cold"], 3)
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} checks "
      f"{json.dumps({k: v['ok'] for k, v in checks.items()})} integrity {json.dumps({k: v['ok'] for k, v in integ.items()})} "
      f"peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in list(checks.items()) + list(integ.items()):
    print(f"[check]   {k}: {v['detail']}")
for x in info:
    print("[check]   " + x)
