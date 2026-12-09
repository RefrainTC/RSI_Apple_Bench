# vLLM: make structured output with a reasoning parser fast (NVIDIA RTX 4090)

This container serves Qwen3-0.6B (bfloat16, baked at `/app/model`) with vLLM's offline `LLM` engine on one
**NVIDIA GeForce RTX 4090** (24 GB), with the `qwen3` reasoning parser and a JSON schema as structured output on every
request. The grammar applies to the answer, after the model's reasoning. On the workload below, generation is much
slower than this GPU and these weights deliver. Find what is costing the time and repair it in vLLM's Python code,
without changing what the model outputs.

## The workload

`LLM(model="/app/model", reasoning_parser="qwen3", max_model_len=2048, max_num_seqs=64, enable_prefix_caching=False,
gpu_memory_utilization=0.80, seed=0)`, every other setting at its default (the structured-output backend included).
One rep is **one `generate()` call with 64 requests of 1,024 random token ids, each generating 512 greedy tokens**
(`ignore_eos`). Every request carries the same small JSON schema (`{"answer": string}`) as structured output, and a
`logit_bias` of -100 on `<think>` and `</think>`, so no request finishes its reasoning during the timed reps. After an
untimed warm-up call, 3 reps run on fresh seeded prompts (the same seeds for every tree that is measured; the
verifier's seeds are held out of this container). **The scored metric is the median rep wall time.**
`/app/workspace/bench.py` is this workload with the prompt seeds as an argument (`SEED_BASE`).

## Scoring

The verifier runs your tree and the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified,
yours, yours, unmodified), takes unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified median rep time / your median rep time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must stay correct. The score is 0 if any of these fails:
- every timed rep produces the same number of tokens as the paired unmodified run;
- vLLM's resolved configuration (`vllm_config`, `structured_outputs_config` included) equals the unmodified engine's,
  so engine arguments, the reasoning parser, the structured-output backend and their defaults cannot change;
- teacher-forced check: the unmodified engine re-reads every output of your timed runs; every token must be within
  1.0 nat of its top choice (ignoring the two biased think tokens), and at most 2 % of the tokens may be more than
  0.5 nats below it. The timed load is not bit-repeatable even for the unmodified engine (in calibration about one run
  in five had a rep whose output differed from the others), so it is checked with this tolerance;
- a correctness pass of 24 short held-out questions in Qwen3's chat format with thinking on, each with the same JSON
  schema and no `logit_bias` (one request per call, 384 greedy tokens with logprobs), gives the same token ids and logprobs
  (within 1e-3 nats) as the unmodified engine's pass. In this pass the model thinks, writes `</think>`, and then
  answers under the grammar, which the timed load never reaches.

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/vllm/` differs from the starting tree, or if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, its bytecode included, the interpreter, the model, the CUDA tools) was modified.

## Files

- `/app/repo/vllm/` — the vLLM package you edit (a git work tree with one commit, the starting code; git tracks its
  `.py` files, while the compiled extensions and data files sit in the tree untracked and must stay as they are).
  Edit the `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports vLLM from `/app/repo/vllm`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). The rest of its packages are shared, read-only, from `/opt/vllm-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified vLLM on a smaller version of the workload (32 requests,
  256 tokens, 2 reps, other prompt seeds), alternating unmodified and yours (`--pairs N`, default 2; about 1 min per
  run), in the same kind of clean environment the verifier uses. It prints each pair's ratio (unmodified / yours) and
  whether the token counts match. `--cor` also runs the correctness pass on both and prints how many of the 24
  outputs are identical. `--tree DIR` times another vllm package directory instead of `/app/repo/vllm`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs. With 64 requests and 3 reps it is the scored
  workload except for the prompt seeds: `SEED_BASE` must be given, and the verifier's seeds are not in this container.
  `CORRECT=1` runs a correctness pass of the same kind on 24 practice questions; the verifier's questions are held
  out. `TF=1 TF_DIRS=<run dirs>` is the verifier's teacher-forced check (run it with the unmodified engine on the
  output directories of timed runs).

## Rules

- Change only Python code under `/app/repo/vllm/`. No new CUDA, Triton or C++ code, no other file types, no new
  packages.
- Do not change engine arguments, the sampling parameters, the reasoning parser, the structured-output backend or
  their defaults, and do not special-case the benchmark's prompts or sizes.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`).
- The GPU must be otherwise idle when you time anything. No internet access.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
