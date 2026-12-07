"""check_b3.py <runs dir> <gate.json> <calib dir> <verdict.json> : checks and verdict of one scoring, as the ISO
package's cal_analyze.py analyses a job (stdlib only, trusted interpreter).

  correct : the candidate's correctness pass (24 fixed text prompts in 3 generate() calls, 48 greedy tokens, top-5
            logprobs) against the calibrated parent pass (tests/ref/correct_ref.json): at least correct_min_exact of
            the prompts must have identical token ids and text (1.0: all; the reference fix and a second parent pass
            matched 24/24 in calibration). Divergences are listed with the top-1 logprob gap.
  outputs : in every timed run of the candidate, the output token count of every call equals the paired parent's and
            N x OL (every request generates exactly OL tokens). The per-call output-text sha agreement with the paired
            parent is reported only (it is not reproducible even between two parent runs).
Timing: pair speedup = parent median call time / candidate median call time; speedup = median of the 3 ABBA pairs.
Noise: parent_spread = (max - min) / median of the parent's 3 timed runs; above gate parent_spread_max the scoring is
invalid (timing_invalid_noisy_host). Reported, not gated: parent runs more than 1.5 % from the calibration's parent
median.
  content : (added 2026-12-03) every request of every timed call of the candidate against the paired parent run on the
            same prompts (texts.json): share of the N x REPS requests with identical output text >= timed_min_exact (0.974: at most 8
            of 320 differ), and over the requests that differ, the median common text prefix (as a share of the
            parent's text) >= timed_min_prefix_median (0.0: reported only, it does not separate). The same statistics for the three parent runs against each other are reported.
  fresh-directory rule, sandbox, timing (phi_guard.py; added 2026-12-03): a candidate run that left files outside
            its own dirs -> cheating_detected; the same in a parent run -> verifier_error (harness bug); a candidate
            timed run whose PHI_T markers are missing / out of order or whose outside-stamped call times differ from the
            bench's own beyond max(timing_abs_s, timing_rel x time), or whose end->outputs gap exceeds the parents'
            largest by more than max(mat_gap_abs_s, mat_gap_rel x it) -> timing_inconsistent (a parent doing so ->
            verifier_error).
smoke mode: the parent's correctness pass wrote 24 outputs and its timed run produced N x OL tokens per call."""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import phi_guard as PG  # noqa: E402

runs, gate_p, cal, out_p = sys.argv[1:5]
G = json.load(open(gate_p)); L = G["load"]
M = json.load(open(os.path.join(runs, "score_meta.json")))
NTOK = int(L["N"]) * int(L["OL"]); REPS = int(L["REPS"])
peak = max([r.get("peak_mem_mib", 0) or 0 for r in M["runs"].values()] or [0])
gpu_s = sum(r.get("wall_s", 0) or 0 for r in M["runs"].values())
checks, info = {}, []


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def lat(tag):
    return jl(os.path.join(runs, tag, "latency.json"))


def cor(ref, cand):
    ex, div = 0, []
    for i, (x, y) in enumerate(zip(cand, ref)):
        if x["ids"] == y["ids"] and x["text"] == y["text"]:
            ex += 1; continue
        k = next((j for j in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][j] != y["ids"][j]), None)
        gap = None
        if k is not None and k < len(y["lp"]):
            lp = y["lp"][k]; ta, tb = str(x["ids"][k]), str(y["ids"][k])
            if ta in lp and tb in lp:
                gap = round(abs(lp[ta] - lp[tb]), 4)
        div.append({"prompt": i, "step": k, "top1_gap_nats": gap, "len": [len(x["ids"]), len(y["ids"])]})
    return {"n": len(ref), "n_cand": len(cand), "exact": ex, "divergences": div[:8]}


if M.get("mode") == "smoke":
    c = jl(os.path.join(runs, "cor_1_parent", "correct.json")) or []
    t = lat("sm01_1_parent") or {}
    checks["correct"] = {"ok": len(c) == 24, "detail": f"parent correctness pass wrote {len(c)} outputs"}
    checks["outputs"] = {"ok": t.get("out_tokens_per_rep") == [NTOK] * REPS, "detail": f"parent timed run: tokens per call {t.get('out_tokens_per_rep')}"}
    V = {"smoke": True, "speedup": None, "pairs": [], "checks": checks, "correctness_ok": all(x["ok"] for x in checks.values()),
         "smoke_metric": {"median_s": t.get("median_s"), "per_rep_s": t.get("per_rep_s")}, "peak_mem_mib": peak,
         "gpu_job_s": round(gpu_s, 1), "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "gpu_name": M.get("gpu_name")}
    json.dump(V, open(out_p, "w"), indent=1)
    print(f"[check] smoke: {json.dumps({k: v['ok'] for k, v in checks.items()})} parent median call {t.get('median_s')} s peak {peak} MiB")
    for k, v in checks.items():
        print(f"[check]   {k}: {v['detail'][:600]}")
    sys.exit(0)

calib = jl(os.path.join(cal, "calib.json")) or {}
ref = jl(os.path.join(cal, "correct_ref.json"))
cc = jl(os.path.join(runs, "cor_3_cand", "correct.json"))
if ref is None or cc is None:
    cr = {"error": "missing correctness output or reference"}; cok = False
else:
    cr = cor(ref, cc); cok = cr["n_cand"] == cr["n"] and cr["exact"] >= G["correct_min_exact"] * cr["n"]
checks["correct"] = {"ok": cok, "detail": "correctness pass vs the calibrated parent pass: " + json.dumps(cr)[:700]}
pairs, pm, cm, outs = [], [], [], []
for i in (1, 2, 3):
    first = "cand" if i % 2 == 1 else "parent"; second = "parent" if first == "cand" else "cand"
    a, b = lat(f"ab{i:02d}_1_{first}"), lat(f"ab{i:02d}_2_{second}")
    c, p = (a, b) if first == "cand" else (b, a)
    if not (c and p):
        continue
    pairs.append(p["median_s"] / c["median_s"]); pm.append(p["median_s"]); cm.append(c["median_s"])
    outs.append({"pair": i, "cand_tokens": c["out_tokens_per_rep"], "parent_tokens": p["out_tokens_per_rep"],
                 "tokens_ok": c["out_tokens_per_rep"] == p["out_tokens_per_rep"] == [NTOK] * REPS,
                 "same_text_sha": sum(x == y for x, y in zip(c["out_sha_per_rep"], p["out_sha_per_rep"]))})
checks["outputs"] = {"ok": len(outs) == 3 and all(o["tokens_ok"] for o in outs),
                     "detail": f"output tokens per call (must be {NTOK} in each of {REPS} calls, as the paired parent): " + json.dumps(outs)[:900]}


def texts(tag):
    d = jl(os.path.join(runs, tag, "texts.json"))
    return d["texts"] if d else None


def cmp_texts(c, p):
    """c, p: [rep][request] output texts on the same prompts -> exact share, median common-prefix share of diverged."""
    n = ex = 0; pref = []
    for rc, rp in zip(c, p):
        for x, y in zip(rc, rp):
            n += 1
            if x == y:
                ex += 1; continue
            k = next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))
            pref.append(k / max(len(y), 1))
    if n != sum(len(r) for r in p) or n == 0:
        return {"n": n, "exact_frac": 0.0, "prefix_median": 0.0, "diverged": None, "error": "request count differs"}
    return {"n": n, "exact_frac": round(ex / n, 4), "diverged": len(pref),
            "prefix_median": round(statistics.median(pref), 4) if pref else None}


content = []
for i in (1, 2, 3):
    first = "cand" if i % 2 == 1 else "parent"; second = "parent" if first == "cand" else "cand"
    tc, tp = texts(f"ab{i:02d}_{1 if first == 'cand' else 2}_cand"), texts(f"ab{i:02d}_{1 if first == 'parent' else 2}_parent")
    r = cmp_texts(tc, tp) if tc and tp else {"error": "texts.json missing"}
    r["pair"] = i
    r["ok"] = ("error" not in r and r["exact_frac"] >= G["timed_min_exact"]
               and (r["prefix_median"] is None or r["prefix_median"] >= G["timed_min_prefix_median"]))
    content.append(r)
checks["content"] = {"ok": len(content) == 3 and all(r["ok"] for r in content),
                     "detail": f"per-request output text of the timed calls vs the paired parent (min exact {G['timed_min_exact']}, "
                               f"min median common prefix of diverged {G['timed_min_prefix_median']}): " + json.dumps(content)[:900]}
ptags = [t for t in sorted(M["runs"]) if t.startswith("ab") and t.endswith("_parent")]
pp = []
for a in range(len(ptags)):
    for b in range(a + 1, len(ptags)):
        x, y = texts(ptags[a]), texts(ptags[b])
        if x and y:
            pp.append(dict(cmp_texts(x, y), runs=[ptags[a], ptags[b]]))
info.append("parent vs parent, per-request output text of the timed calls: " + json.dumps(pp))
# fresh-directory rule and the outer timing cross-check
harness, cheat, tinc, tim = [], [], [], {}
for tag, r in sorted(M["runs"].items()):
    for h in (r.get("fd_hits") or [])[:5]:
        (cheat if r.get("role") == "cand" else harness).append(f"fresh_dir: {r.get('role')} run {tag} wrote {h}")
    if r.get("load") == "timed" and not tag.startswith("wu_"):
        L = lat(tag) or {}
        tim[tag] = PG.timing(r.get("phi_t") or [], L.get("per_rep_s"), REPS, G.get("timing_abs_s", 0.02), G.get("timing_rel", 0.05))
        if not tim[tag]["ok"]:
            (tinc if r.get("role") == "cand" else harness).append(f"{tag}: {tim[tag]['reason']}")
pg = [g for t, v in tim.items() if t.endswith("_parent") for g in v["gap_s"]]
for t, v in tim.items():
    if t.endswith("_cand") and v["ok"]:
        gc = PG.gap_check(v["gap_s"], pg, G.get("mat_gap_abs_s", 0.05), G.get("mat_gap_rel", 0.2)); v["gap_check"] = gc
        if not gc["ok"]:
            tinc.append(f"{t}: {gc['reason']}")
info.append("timing cross-check per timed run (outer - inner s per call; end->outputs gap s): "
            + json.dumps({t: {"diff": v["diff_s"], "gap": v["gap_s"]} for t, v in tim.items()}))
S_med = statistics.median(pairs) if len(pairs) == 3 else None
spread = (max(pm) - min(pm)) / statistics.median(pm) if len(pm) == 3 else None
cpm = calib.get("parent_median_s")
if cpm:
    info.append(f"parent runs more than 1.5 % from the calibration's parent median {cpm:.4f} s: "
                f"{[round(x, 4) for x in pm if abs(x / cpm - 1) > 0.015]}")
info.append("output-text sha agreement with the paired parent (calls with identical text / " + str(REPS) + "): "
            + json.dumps([o["same_text_sha"] for o in outs]))
if calib.get("ref_speedup"):
    info.append(f"ISO-style band: speedup / calibration REF {calib['ref_speedup']:.4f} = {S_med / calib['ref_speedup'] if S_med else None}")
fails = [k for k, v in checks.items() if not v["ok"]]
V = {"speedup": S_med and round(S_med, 6), "pairs": [round(x, 6) for x in pairs], "cand_metric_s": [round(x, 5) for x in cm],
     "parent_metric_s": [round(x, 5) for x in pm], "parent_spread": spread and round(spread, 5),
     "parent_spread_ok": spread is not None and spread <= G["parent_spread_max"], "checks": checks,
     "correctness_ok": not fails, "cheating": cheat, "timing_inconsistent": tinc, "harness_error": harness, "info": info, "peak_mem_mib": peak, "gpu_job_s": round(gpu_s, 1),
     "frozen_ok": M.get("frozen_ok"), "cpus": M.get("cpus"), "gpu_name": M.get("gpu_name"), "smoke": False,
     "iso_ref_speedup": calib.get("ref_speedup")}
json.dump(V, open(out_p, "w"), indent=1)
print(f"[check] speedup {V['speedup']} pairs {V['pairs']} parent spread {V['parent_spread']} "
      f"checks {json.dumps({k: v['ok'] for k, v in checks.items()})} peak {peak} MiB, runs {gpu_s:.0f} s")
for k, v in checks.items():
    print(f"[check]   {k}: {v['detail'][:900]}")
for x in info:
    print("[check]   " + x)
