"""bench.py --seed-base N [--out DIR] : this task's workload, for your own measurements (run it with
/app/venv/bin/python3). The scored runs use the same engine, prompt generator and sizes on prompt sets that are not
given here; pick your own seed base (/app/dev_bench.sh uses 2000).

Engine, with vLLM's defaults as benchmarks/benchmark_latency.py builds it at this commit (CUDA graphs on, V0 engine):
    LLM(model="RedHatAI/Meta-Llama-3-8B-Instruct-FP8", gpu_memory_utilization=0.85, seed=0)
Requests: one batch of BS prompts of IN random token ids (ids 100..9999, seeded per call), greedy, exactly OL output
tokens per request (ignore_eos). WARM untimed generate() calls on their own prompt sets, then REPS timed generate()
calls, call r on the prompt set seeded by N + r.
Metric: median wall time of the REPS timed calls (s), lower is better.
Env: BS (8) IN (32) OL (128) REPS (10) WARM (3). Writes <out>/latency.json (default: the current directory)."""
import argparse, hashlib, json, os, random, statistics, sys
from time import perf_counter, sleep

ap = argparse.ArgumentParser(); ap.add_argument("--seed-base", type=int, required=True); ap.add_argument("--out", default=".")
a = ap.parse_args()
OUT = a.out; SB = a.seed_base
BS = int(os.environ.get("BS", "8")); IN = int(os.environ.get("IN", "32")); OL = int(os.environ.get("OL", "128"))
REPS = int(os.environ.get("REPS", "10")); WARM = int(os.environ.get("WARM", "3"))
MODEL = os.environ.get("MODEL", "RedHatAI/Meta-Llama-3-8B-Instruct-FP8")


def prompts_for(seed):
    rng = random.Random(1_000_003 * (seed + 1))
    return [{"prompt_token_ids": [rng.randrange(100, 10000) for _ in range(IN)]} for _ in range(BS)]


from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=MODEL, gpu_memory_utilization=0.85, seed=0)
sp = SamplingParams(temperature=0, max_tokens=OL, ignore_eos=True)
for w in range(WARM):
    llm.generate(prompts_for(10_000 + SB + w), sp, use_tqdm=False)
import torch  # noqa: E402

torch.cuda.synchronize(); sleep(2.0)
walls, digests, ntok = [], [], 0
for r in range(REPS):
    t = perf_counter(); res = llm.generate(prompts_for(SB + r), sp, use_tqdm=False); walls.append(perf_counter() - t)
    for o in sorted(res, key=lambda o: int(o.request_id)):
        ids = list(o.outputs[0].token_ids); ntok += len(ids)
        digests.append(hashlib.sha256(str(ids).encode()).hexdigest()[:16])
r = {"metric_s": statistics.median(walls), "per_call_s": [round(x, 5) for x in walls], "bs": BS, "in": IN, "ol": OL,
     "reps": REPS, "seed_base": SB, "out_tokens": [ntok], "out_digest_first_pass": digests}
json.dump(r, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
print(f"median call {r['metric_s']:.4f} s over {REPS} calls (batch {BS}, {IN} in, {OL} out)")
