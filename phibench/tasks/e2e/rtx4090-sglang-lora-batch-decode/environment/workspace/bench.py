"""bench.py --seed-base N [--out DIR] : this task's workload, for your own measurements (run it with
/app/venv/bin/python3). The scored runs use the same engine, prompt generator and sizes on prompt sets that are not
given here; pick your own seed base (/app/dev_bench.sh uses 2000).

Engine (offline, SGLang 0.4.7):
    sglang.Engine(model_path=<Qwen/Qwen2.5-1.5B-Instruct snapshot>, lora_paths=["lora0=/app/lora/qwen15_r16",
        "lora1=/app/lora/qwen15_r16b"], mem_fraction_static=0.80, random_seed=0, attention_backend="triton",
        sampling_backend="pytorch", disable_radix_cache=True, cuda_graph_max_bs=64, max_loras_per_batch=4)
Requests: N_REQ prompts of IN random token ids (ids 100..29999, one seeded prompt set per call), every request on
adapter lora0, greedy, exactly OL output tokens (ignore_eos). One untimed 8-request warm-up (prompt set N + 1000), then
REPS timed generate() calls, call r (1..REPS) on prompt set N + r.
Metric: median wall time of the REPS timed calls (s), lower is better.
Env: N_REQ (64) IN (256) OL (256) REPS (5) SGLANG_PORT_BASE (engine port, optional).
Writes <out>/latency.json (default: the current directory)."""
import argparse, hashlib, json, os, random, statistics, time

# everything runs inside main(): SGLang starts its scheduler processes with the "spawn" method, which re-imports this
# module in each child
E = os.environ.get
NREQ = int(E("N_REQ", "64")); IN = int(E("IN", "256")); OL = int(E("OL", "256")); REPS = int(E("REPS", "5"))


def pset(seed):
    r = random.Random(seed)
    return [[r.randrange(100, 30000) for _ in range(IN)] for _ in range(NREQ)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed-base", type=int, required=True); ap.add_argument("--out", default=".")
    a = ap.parse_args()
    import sglang as sgl
    from huggingface_hub import snapshot_download
    M = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", local_files_only=True)
    kw = dict(model_path=M, mem_fraction_static=0.80, random_seed=0, log_level="error",
              lora_paths=["lora0=/app/lora/qwen15_r16", "lora1=/app/lora/qwen15_r16b"],
              attention_backend="triton", sampling_backend="pytorch", disable_radix_cache=True, cuda_graph_max_bs=64,
              max_loras_per_batch=4)
    if E("SGLANG_PORT_BASE"):
        kw["port"] = int(E("SGLANG_PORT_BASE"))
    llm = sgl.Engine(**kw)
    sp = lambda ol: {"temperature": 0, "max_new_tokens": ol, "ignore_eos": True}
    llm.generate(input_ids=pset(a.seed_base + 1000)[:8], sampling_params=sp(8), lora_path=["lora0"] * 8)
    ts, ntoks, shas = [], [], []
    for rep in range(1, REPS + 1):
        prompts = pset(a.seed_base + rep)
        t = time.perf_counter(); res = llm.generate(input_ids=prompts, sampling_params=sp(OL), lora_path=["lora0"] * NREQ)
        ts.append(time.perf_counter() - t)
        ntoks.append(sum(r["meta_info"]["completion_tokens"] for r in res))
        shas.append(hashlib.sha256(json.dumps([r["text"] for r in res]).encode()).hexdigest()[:16])
    d = {"metric_s": statistics.median(ts), "per_call_s": [round(x, 5) for x in ts], "out_tokens_per_call": ntoks,
         "out_sha_per_call": shas, "n_req": NREQ, "in": IN, "ol": OL, "reps": REPS, "seed_base": a.seed_base}
    json.dump(d, open(os.path.join(a.out, "latency.json"), "w"), indent=1)
    print(f"median call {d['metric_s']:.4f} s over {REPS} calls ({NREQ} requests x {OL} tokens, adapter lora0)")
    llm.shutdown()


if __name__ == "__main__":
    main()
