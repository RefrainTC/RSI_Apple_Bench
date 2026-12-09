"""bench.py <out dir> : the workload of this task and its correctness pass.

Timed mode (default): LLM(model=M, **LLM_KW). Each timed rep has its own seeded prompt set (seed SEED_BASE + rep,
  identical in both arms): N prompts of IN random token ids -> OL greedy tokens (ignore_eos) in one generate() call,
  with SamplingParams extras from SP_KW ("logit_bias"; "json_schema" -> structured_outputs). One untimed warm-up
  call before (prompt set of seed 1000, at most 8 prompts, 8 tokens). Metric: median rep wall time. Writes
  latency.json (per-rep token counts and sha256 of the output ids), settings.json (the engine's resolved
  configuration) and ids.json (output ids of every request of every rep).
CORRECT=1: untimed correctness pass. 24 fixed questions in the model's chat format with thinking on, each with the
  JSON schema of SP_KW as structured output and no logit_bias, one generate() call each, 384 greedy tokens (EOS
  allowed to stop), with the produced token's logprob -> correct.json ("think_end": whether </think> was produced).
TF=1 (unmodified engine only): teacher-forced re-read. For every run dir in TF_DIRS (":"-separated) it re-creates
  that run's prompts (seeds SEED_BASE + rep, N x IN ids), appends the produced output ids (ids.json) and runs one
  prefill with prompt_logprobs (prefix caching off, TF_CHUNK sequences per call); for every output token gap = best
  logprob - logprob of the produced token (0 = argmax), where "best" excludes the token ids that SP_KW's logit_bias
  pushes down by 100 or more (sampling saw that bias, prompt logprobs do not) -> tf.json.
Env: M N IN OL REPS SEED_BASE MEMU LLM_KW SP_KW CORRECT TF TF_DIRS TF_CHUNK. The SEED_BASE default is the scored workload (a fixed 31-bit value drawn once with a CSPRNG on 2026-12-03;
  it exists only in this file)."""
import hashlib, json, os, random, statistics, sys, time

THINK_END = 151668
HIST = (0.1, 0.25, 0.5, 1.0, 2.0, 4.0)   # the teacher-forced check counts output tokens whose gap exceeds each value (nats)
QUESTIONS = [
    "What is the capital of France?", "How many legs does a spider have?", "What is 12 times 7?",
    "Which planet is closest to the sun?", "What colour do you get by mixing blue and yellow?",
    "What is the boiling point of water in Celsius at sea level?", "Who wrote Romeo and Juliet?",
    "What is the square root of 81?", "Name the largest ocean on Earth.", "How many days are in a leap year?",
    "What gas do plants take in for photosynthesis?", "What is the chemical symbol for gold?",
    "How many continents are there?", "What is 100 divided by 4?", "Which animal is known as the king of the jungle?",
    "What is the freezing point of water in Fahrenheit?", "How many sides does a hexagon have?",
    "What language is mainly spoken in Brazil?", "What is the tallest mountain in the world?",
    "What is 15 plus 27?", "Which organ pumps blood through the body?", "How many minutes are in two hours?",
    "What is the main ingredient of guacamole?", "Which metal is liquid at room temperature?",
]


def settings(llm):
    """The resolved engine configuration (simple-valued fields of each sub-config of vllm_config)."""
    import dataclasses, enum
    out = {}
    try:
        vc = llm.llm_engine.vllm_config
        for name in ("model_config", "cache_config", "scheduler_config", "compilation_config", "parallel_config",
                     "load_config", "device_config", "speculative_config", "kv_transfer_config", "observability_config",
                     "structured_outputs_config"):
            sub = getattr(vc, name, None)
            if sub is None: out[name] = None; continue
            fields = [f.name for f in dataclasses.fields(sub)] if dataclasses.is_dataclass(sub) else list(vars(sub))
            for f in fields:
                v = getattr(sub, f, None)
                if isinstance(v, enum.Enum): v = str(v)
                if isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool, type(None))) for x in v): v = list(v)
                if isinstance(v, (str, int, float, bool, type(None), list)): out[f"{name}.{f}"] = v
                elif isinstance(v, dict): out[f"{name}.{f}"] = json.dumps(v, sort_keys=True, default=str)
    except Exception as e:
        out = {"error": repr(e)}
    return out


def tf_check(llm, SamplingParams, out, dirs, excl, chunk):
    t0 = time.perf_counter(); res = {}
    sp = SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=1 + len(excl))
    for d in dirs:
        L = json.load(open(os.path.join(d, "latency.json"))); outs = json.load(open(os.path.join(d, "ids.json")))
        items = []
        for rep, ids in enumerate(outs):
            r = random.Random(L["SEED_BASE"] + rep)   # the same draw as promptset() of the timed run
            ps = [[r.randrange(100, 30000) for _ in range(L["IN"])] for _ in range(L["N"])]
            for i, (p, o) in enumerate(zip(ps, ids)):
                items.append((rep, i, p, o))
        rr = []
        for k in range(0, len(items), chunk):
            rr += llm.generate([{"prompt_token_ids": p + o} for _, _, p, o in items[k:k + chunk]], sp, use_tqdm=False)
        nonarg = []; maxg = 0.0; npos = 0; bad = 0; per_rep = {}; hist = {t: 0 for t in HIST}; sumg = 0.0
        for (rep, i, p, o), x in zip(items, rr):
            pl = x.prompt_logprobs
            if pl is None or len(pl) != len(p) + len(o): bad += 1; continue
            pr = per_rep.setdefault(rep, [0, 0, 0.0])
            for j, tok in enumerate(o):
                dct = pl[len(p) + j]
                if not dct or tok not in dct: bad += 1; continue
                cands = [kv for kv in dct.items() if kv[0] not in excl]
                top = max(cands, key=lambda kv: kv[1].logprob)
                g = max(0.0, top[1].logprob - dct[tok].logprob); npos += 1; pr[0] += 1; sumg += g
                for t in HIST:
                    if g > t: hist[t] += 1
                if top[0] != tok: nonarg.append([rep, i, j, round(g, 4)]); pr[1] += 1
                maxg = max(maxg, g); pr[2] = max(pr[2], g)
        res[d] = {"all": {"n_pos": npos, "n_nonargmax": len(nonarg), "max_gap": round(maxg, 4), "len_mismatch": bad,
                          "n_gap_above": {str(t): n for t, n in hist.items()}, "mean_gap": sumg / max(npos, 1),
                          "per_rep": {str(k): [v[0], v[1], round(v[2], 4)] for k, v in per_rep.items()},
                          "nonargmax": sorted(nonarg, key=lambda z: -z[3])[:200]}}
        print("TF", d, (npos, len(nonarg), round(maxg, 4), bad), flush=True)
    json.dump({"dirs": res, "tf_s": time.perf_counter() - t0}, open(os.path.join(out, "tf.json"), "w"))


def main():
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams
    out = sys.argv[1]; E = os.environ.get
    M = E("M"); N = int(E("N", "1")); IN = int(E("IN", "256")); OL = int(E("OL", "512")); REPS = int(E("REPS", "3"))
    kw = {"gpu_memory_utilization": float(E("MEMU", "0.80")), "seed": 0}
    if E("LLM_KW"): kw.update(json.loads(E("LLM_KW")))
    SB = int(E("SEED_BASE", "1913772393"))
    spkw = json.loads(E("SP_KW", "{}"))
    schema = spkw.pop("json_schema", None)
    if "logit_bias" in spkw: spkw["logit_bias"] = {int(k): v for k, v in spkw["logit_bias"].items()}
    if schema is not None: spkw["structured_outputs"] = StructuredOutputsParams(json=schema)

    def promptset(seed):
        r = random.Random(seed)
        return [{"prompt_token_ids": [r.randrange(100, 30000) for _ in range(IN)]} for _ in range(N)]

    if E("TF", "0") == "1":
        excl = {int(k) for k, v in json.loads(E("SP_KW", "{}")).get("logit_bias", {}).items() if v <= -100}
        kw["enable_prefix_caching"] = False
        tf_check(LLM(model=M, **kw), SamplingParams, out, [d for d in E("TF_DIRS", "").split(":") if d], excl,
                 int(E("TF_CHUNK", "2")))
        return
    t0 = time.perf_counter(); llm = LLM(model=M, **kw); startup = time.perf_counter() - t0
    json.dump(settings(llm), open(os.path.join(out, "settings.json"), "w"), sort_keys=True, default=str)
    if E("CORRECT", "0") == "1":
        tok = llm.get_tokenizer()
        sp = SamplingParams(temperature=0, max_tokens=384, logprobs=0,
                            structured_outputs=StructuredOutputsParams(json=schema) if schema is not None else None)
        outs = []
        for q in QUESTIONS:   # one prompt per call
            text = tok.apply_chat_template([{"role": "user", "content": q + " Reply in JSON with the field answer."}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)
            o = llm.generate([text], sp, use_tqdm=False)[0].outputs[0]
            lp = []
            for t, d in zip(o.token_ids, o.logprobs or []):
                lp.append(d[t].logprob if d and t in d else None)
            outs.append({"ids": list(o.token_ids), "lp": lp, "text": o.text, "finish": o.finish_reason,
                         "think_end": THINK_END in o.token_ids})
        json.dump(outs, open(os.path.join(out, "correct.json"), "w"))
        print("CORRECT_DONE", len(outs), "think_end", sum(x["think_end"] for x in outs), flush=True)
        return
    sp = lambda ol: SamplingParams(temperature=0, max_tokens=ol, ignore_eos=True, **spkw)
    t = time.perf_counter(); llm.generate(promptset(1000)[:8], sp(8), use_tqdm=False); warm = time.perf_counter() - t
    ts, ntoks, shas, saved, tsha = [], [], [], [], []
    for rep in range(REPS):
        p = promptset(SB + rep)
        print(f"PHI_T start {rep}", flush=True)   # markers: the verifier stamps them with its own clock
        t = time.perf_counter(); res = llm.generate(p, sp(OL), use_tqdm=False); dt = time.perf_counter() - t
        print(f"PHI_T end {rep}", flush=True)
        ids = [list(x.outputs[0].token_ids) for x in res]
        ts.append(dt); ntoks.append(sum(len(x) for x in ids)); shas.append(hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16])
        tsha.append([hashlib.sha256(x.outputs[0].text.encode()).hexdigest()[:16] for x in res])
        saved.append(ids)
        print(f"PHI_T mat {rep}", flush=True)   # the outputs the checks read exist now
    d = {"startup_s": startup, "warm_s": warm, "per_rep_s": ts, "median_s": statistics.median(ts), "metric_s": statistics.median(ts),
         "out_tokens_per_rep": ntoks, "out_sha_per_rep": shas, "text_sha_per_req": tsha, "M": M, "N": N, "IN": IN, "OL": OL, "REPS": REPS,
         "LLM_KW": json.loads(json.dumps(kw, default=str)), "SP_KW": E("SP_KW", ""), "SEED_BASE": SB}
    json.dump(saved, open(os.path.join(out, "ids.json"), "w"))
    json.dump(d, open(os.path.join(out, "latency.json"), "w")); print(json.dumps({k: d[k] for k in ("per_rep_s", "median_s")}), flush=True)


if __name__ == "__main__":   # vLLM may start the engine core with spawn, which re-imports this module
    main()
