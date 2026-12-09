"""bench.py <out dir> : the timed workload this task is scored on (a copy of the scorer's timed part).

Offline sglang.Engine, greedy, ignore_eos. One rep = one generate() call of N requests, each IN random token ids ->
OL tokens, every request with return_logprob=True and top_logprobs_num=LOGPROB (the sampled token's logprob and the
top LOGPROB logprobs at every output position), no streaming. One untimed 8-request warm-up (8 tokens), then REPS reps,
rep k on prompts drawn from seed SEED_BASE + k (required; the scored prompt seeds are held by the verifier and are not
in this container). Metric: median rep wall time.
Writes <out>/latency.json (with a per-rep digest of output ids, text, logprobs and top-logprob lists, logprobs rounded
to 1e-3) and <out>/settings.json (the live engine's ServerArgs). The engine needs SGLANG_DISABLE_CUDNN_CHECK=1 in the
environment (set in this image).
Env: M N IN OL REPS LOGPROB SEED_BASE MEMF SGL_KW (JSON engine kwargs) SGLANG_PORT_BASE."""
import dataclasses, hashlib, json, os, random, statistics, sys, time


def main():
    import sglang as sgl
    out = sys.argv[1]; E = os.environ.get
    M = E("M", "/app/model"); N = int(E("N", "192")); IN = int(E("IN", "64")); OL = int(E("OL", "2048"))
    REPS = int(E("REPS", "3")); LOGPROB = int(E("LOGPROB", "20")); SB = int(E("SEED_BASE"))  # required
    kw = dict(model_path=M, mem_fraction_static=float(E("MEMF", "0.80")), random_seed=0, log_level="error")
    if E("SGLANG_PORT_BASE"): kw["port"] = int(E("SGLANG_PORT_BASE"))
    kw.update(json.loads(E("SGL_KW", '{"attention_backend": "triton", "sampling_backend": "pytorch", '
                                      '"max_running_requests": 256, "disable_radix_cache": true}')))
    ids = lambda r, n: [r.randrange(100, 30000) for _ in range(n)]
    pset = lambda seed: (lambda r: [ids(r, IN) for _ in range(N)])(random.Random(seed))
    t0 = time.perf_counter(); llm = sgl.Engine(**kw); startup = time.perf_counter() - t0
    sa = dataclasses.asdict(llm.server_args)
    json.dump({k: v for k, v in sa.items() if isinstance(v, (str, int, float, bool, type(None)))},
              open(os.path.join(out, "settings.json"), "w"), sort_keys=True)
    sp = lambda ol: {"temperature": 0, "max_new_tokens": ol, "ignore_eos": True}
    lpkw = dict(return_logprob=True, top_logprobs_num=LOGPROB) if LOGPROB else {}

    def digest(res):
        h = []
        for r in res:
            x = {"ids": r.get("output_ids"), "text": r.get("text")}
            if LOGPROB:
                mi = r["meta_info"]
                x["lp"] = [round(t[0], 3) for t in mi["output_token_logprobs"]]
                x["top"] = [[(round(t[0], 3), t[1]) for t in d] for d in mi["output_top_logprobs"]]
            h.append(x)
        return hashlib.sha256(json.dumps(h).encode()).hexdigest()[:16]

    llm.generate(input_ids=pset(SB + 10000)[:8], sampling_params=sp(8), **lpkw)  # warm-up
    ts, ntoks, shas = [], [], []
    for rep in range(REPS):
        p = pset(SB + rep)
        t = time.perf_counter(); res = llm.generate(input_ids=p, sampling_params=sp(OL), **lpkw); ts.append(time.perf_counter() - t)
        ntoks.append(sum(x["meta_info"]["completion_tokens"] for x in res)); shas.append(digest(res))
    d = {"metric_s": statistics.median(ts), "per_rep_s": ts, "startup_s": startup, "out_tokens_per_rep": ntoks,
         "out_sha_per_rep": shas}
    json.dump(d, open(os.path.join(out, "latency.json"), "w"))
    print(json.dumps({k: d[k] for k in ("metric_s", "per_rep_s", "out_tokens_per_rep")}))
    llm.shutdown()


if __name__ == "__main__":
    main()
