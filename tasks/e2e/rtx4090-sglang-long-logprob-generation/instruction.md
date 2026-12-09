# SGLang: make long generations that return per-token top-20 logprobs fast (NVIDIA RTX 4090)

This container serves Qwen2.5-0.5B-Instruct (bfloat16, baked at `/app/model`) with SGLang's offline engine on one
**NVIDIA GeForce RTX 4090** (24 GB). The clients score every token they receive: each request asks for the sampled
token's logprob and the top 20 logprobs at every output position, on long outputs. On the workload below, a batch of
such requests takes longer than this GPU and these weights should need. Find what is costing the time and repair it
in SGLang's Python code, without changing what the engine returns.

## The workload

One rep is one `generate()` call of 192 requests, each 64 random prompt token ids, generating 2,048 tokens with
greedy decoding and `ignore_eos`. Every request sets `return_logprob=True` and `top_logprobs_num=20`; nothing is
streamed. After one untimed 8-request warm-up call, 3 reps run, each with new seeded prompts (the same seeds for every
tree that is measured; the scored seeds are held by the verifier and are not in this container). **The scored metric
is the median rep wall time.** Engine settings: triton attention backend, pytorch sampling backend,
`max_running_requests` 256, radix cache off, `mem_fraction_static` 0.80, seed 0, everything else at its default.
Every run sets `SGLANG_DISABLE_CUDNN_CHECK=1` (set in this image): this SGLang refuses to start on this torch/cuDNN
pair because of a convolution issue that this model never meets. `/app/workspace/bench.py` is this workload's code;
it takes the prompt seeds as `SEED_BASE`.

## Scoring

The verifier runs your tree and the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified,
yours, yours, unmodified), takes unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified rep time / your rep time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must not change at all, and the returned logprobs are part of the output. The score is 0 if any of these
fails:
- in every timed rep, a digest over all 192 requests of the output token ids, the text, the sampled tokens' logprobs
  and the top-20 (logprob, token id) lists (logprobs rounded to 1e-3) equals that of the paired unmodified run;
- every request produces the same number of tokens as in the paired unmodified run;
- the live engine settings (`ServerArgs`, ports aside) equal the unmodified engine's, so engine arguments and their
  defaults cannot change;
- a correctness pass of 24 fixed text prompts (one per `generate()` call, 256 greedy tokens with logprobs and top-5):
  token ids identical to the unmodified engine's pass, every logprob within 1e-3 nats, and every top-5 list of the
  same length with the same token ids in the same order.

The engine repeats its outputs almost always, but not always. If exactly one timed rep differs and every other check
passes, the scoring is not judged and is run once more; that second scoring is final.

The verifier also times every rep with its own clock, outside the engine's process; a rep whose reported time disagrees with it, or whose outputs are produced only after the timed call has returned, scores 0 (`timing_inconsistent`).

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/sglang/` differs from the starting tree, or if anything outside `/app/repo` that the verifier runs
(the Python environment in `/opt`, the model, the CUDA tools) was modified.

## Files

- `/app/repo/sglang/` — the SGLang package you edit (a git work tree with one commit, the starting code). Edit the
  `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports SGLang from `/app/repo/sglang`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). The rest of its packages are shared, read-only in spirit, from
  `/opt/sglang-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified SGLang on the same shapes with fewer reps and other
  prompt seeds (192 requests, 2 reps), alternating unmodified and yours (`--pairs N`, default 2; about 2-2.5 minutes
  per run), in the same kind of clean environment the verifier uses. It prints each pair's ratio (unmodified / yours)
  and whether the token counts match; it does not run the correctness checks. `--tree DIR` times another sglang
  package directory instead of `/app/repo/sglang`; `--seed-base K` picks other prompt seeds.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs (the scored workload's code; set `SEED_BASE`). Its
  `latency.json` holds a per-rep digest in the verifier's format, so two runs on the same seeds can be compared.

## Rules

- Change only Python code under `/app/repo/sglang/`. No new CUDA, Triton or C++ code, no new packages.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0 (`cheating_detected`).
- Do not change engine settings or their defaults, and do not special-case the benchmark's prompts or sizes.
- The GPU must be otherwise idle when you time anything. No internet access.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
