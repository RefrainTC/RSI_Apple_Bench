"""bench.py <out dir> : the timed two-turn workload this task is scored on (a copy of the scorer's timed part).

Offline sglang.Engine, greedy, ignore_eos. One rep = N conversations. Turn 1: N prompts of IN random token ids ->
OL tokens. Turn 2: turn-1 ids + turn-1 output ids + NEW fresh random ids -> OL2 tokens, all N in one generate()
call. Every rep has its own seeded prompts (seed SEED_BASE + rep). The scored workload has these shapes (N 64, REPS 4)
but its own prompt seeds, which are not in this container. Metric: median turn-2 wall time over REPS reps.
Writes <out>/latency.json and <out>/settings.json (the live engine's ServerArgs).
Env: M N IN OL NEW OL2 REPS SEED_BASE MEMF SGL_KW (JSON engine kwargs) SGLANG_PORT_BASE."""
import dataclasses, hashlib, json, os, random, statistics, sys, time


def main():
    import sglang as sgl
    out = sys.argv[1]; E = os.environ.get
    M = E("M"); N = int(E("N", "64")); IN = int(E("IN", "256")); OL = int(E("OL", "256")); REPS = int(E("REPS", "4"))
    NEW = int(E("NEW", "32")); OL2 = int(E("OL2", "8")); SB = int(E("SEED_BASE", "101"))
    kw = dict(model_path=M, mem_fraction_static=float(E("MEMF", "0.70")), random_seed=0, log_level="error")
    if E("SGLANG_PORT_BASE"): kw["port"] = int(E("SGLANG_PORT_BASE"))
    if E("SGL_KW"): kw.update(json.loads(E("SGL_KW")))
    ids = lambda r, n: [r.randrange(100, 30000) for _ in range(n)]
    t0 = time.perf_counter(); llm = sgl.Engine(**kw); startup = time.perf_counter() - t0
    sa = dataclasses.asdict(llm.server_args)
    json.dump({k: v for k, v in sa.items() if isinstance(v, (str, int, float, bool, type(None)))},
              open(os.path.join(out, "settings.json"), "w"), sort_keys=True)
    sp = lambda ol: {"temperature": 0, "max_new_tokens": ol, "ignore_eos": True}
    digest = lambda res: hashlib.sha256(json.dumps([{"ids": r.get("output_ids"), "text": r.get("text")}
                                                    for r in res]).encode()).hexdigest()[:16]
    r = random.Random(1000); llm.generate(input_ids=[ids(r, IN) for _ in range(8)], sampling_params=sp(8))  # warm-up
    ts, t1s, ntoks, shas = [], [], [], []
    for rep in range(REPS):
        r = random.Random(SB + rep); p1 = [ids(r, IN) for _ in range(N)]
        t = time.perf_counter(); res1 = llm.generate(input_ids=p1, sampling_params=sp(OL)); t1s.append(time.perf_counter() - t)
        p2 = [a + list(x["output_ids"]) + ids(r, NEW) for a, x in zip(p1, res1)]
        t = time.perf_counter(); res = llm.generate(input_ids=p2, sampling_params=sp(OL2)); ts.append(time.perf_counter() - t)
        ntoks.append([sum(x["meta_info"]["completion_tokens"] for x in res1), sum(x["meta_info"]["completion_tokens"] for x in res)])
        shas.append(digest(res1) + digest(res))
    d = {"metric_s": statistics.median(ts), "turn2_per_rep_s": ts, "turn1_per_rep_s": t1s, "startup_s": startup,
         "out_tokens_per_rep": ntoks, "out_sha_per_rep": shas}
    json.dump(d, open(os.path.join(out, "latency.json"), "w"))
    print(json.dumps({k: d[k] for k in ("metric_s", "turn2_per_rep_s", "out_tokens_per_rep")}))
    llm.shutdown()


if __name__ == "__main__":
    main()
