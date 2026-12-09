"""bench.py --suffix-base N [--out DIR] : this task's workload, for your own measurements (run it with
/app/venv/bin/python3). The scored runs use the same engine, prompt template and sizes on a question set that is not
given here; pick your own SUFFIX base (/app/dev_bench.sh uses 2000).

Engine, built as vLLM's benchmarks/benchmark_prefix_caching.py builds it at this commit (that file is next to this one;
only its fixed PROMPT is used here):
    LLM(model="RedHatAI/Meta-Llama-3-8B-Instruct-FP8", tokenizer_mode="auto", trust_remote_code=True,
        enforce_eager=True, use_v2_block_manager=True, enable_prefix_caching=True, gpu_memory_utilization=0.85)
Requests: REPEAT prompts = the fixed ~645-token PROMPT as a shared prefix + a different short question per request
(question indices N .. N+REPEAT-1). SamplingParams(temperature=0, max_tokens=OL, ignore_eos=True).
generate() is called twice on the same prompts; the first call starts from an empty prefix cache.
Metric: wall time of the first generate() call (s), lower is better. The second call is reported, not scored.
Env: OL (200) REPEAT (100). Writes <out>/latency.json (default: the current directory)."""
import argparse, ast, hashlib, json, os, sys
from time import perf_counter, sleep

ap = argparse.ArgumentParser(); ap.add_argument("--suffix-base", type=int, required=True); ap.add_argument("--out", default=".")
a = ap.parse_args()
OUT = a.out; SB = a.suffix_base
OL = int(os.environ.get("OL", "200")); REPEAT = int(os.environ.get("REPEAT", "100"))
MODEL = os.environ.get("MODEL", "RedHatAI/Meta-Llama-3-8B-Instruct-FP8")
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_prefix_caching.py")).read()
PROMPT = next(ast.literal_eval(n.value) for n in ast.parse(src).body
              if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PROMPT" for t in n.targets))
TOPICS = ["the first column", "the last column", "the row with the largest value", "the row with the smallest value",
          "any duplicated entries", "the overall trend", "missing or empty cells", "the second row",
          "the middle rows", "the header names"]


def question(i):
    return (f"\n\nQuestion {i}: Look at {TOPICS[i % len(TOPICS)]} of the table above and write a detailed, "
            f"numbered explanation of what it shows, citing at least {3 + i % 5} specific values.")


prompts = [PROMPT + question(SB + i) for i in range(REPEAT)]
from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=MODEL, tokenizer_mode="auto", trust_remote_code=True, enforce_eager=True, use_v2_block_manager=True,
          enable_prefix_caching=True, gpu_memory_utilization=0.85)
sp = SamplingParams(temperature=0, max_tokens=OL, ignore_eos=True)
import torch  # noqa: E402

torch.cuda.synchronize(); sleep(2.0)
walls, outs = [], []
for k in range(2):
    t = perf_counter(); res = llm.generate(prompts, sp, use_tqdm=False); walls.append(perf_counter() - t)
    outs.append([hashlib.sha256(str(list(o.outputs[0].token_ids)).encode()).hexdigest()[:16]
                 for o in sorted(res, key=lambda o: int(o.request_id))])
r = {"metric_s": walls[0], "second_pass_s": walls[1], "ol": OL, "repeat": REPEAT, "suffix_base": SB,
     "out_tokens": [sum(len(o.outputs[0].token_ids) for o in res)], "out_digest_first_pass": outs[0]}
json.dump(r, open(os.path.join(OUT, "latency.json"), "w"), indent=1)
print(f"first pass {walls[0]:.4f} s, second pass {walls[1]:.4f} s ({REPEAT} requests x {OL} tokens)")
