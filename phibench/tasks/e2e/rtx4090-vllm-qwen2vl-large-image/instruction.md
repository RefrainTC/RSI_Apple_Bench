# vLLM: make large-image requests fast on Qwen2-VL (NVIDIA RTX 4090)

This container serves Qwen2-VL-2B-Instruct (bfloat16, baked at `/app/model`) with vLLM's offline `LLM` engine on one
**NVIDIA GeForce RTX 4090** (24 GB). The workload sends one large image per request. On this workload, requests take
much longer than this GPU and these weights should need. Find what is costing the time and repair it in vLLM's Python
code, keeping what the model computes the same.

## The workload

`LLM(model="/app/model", max_model_len=4096, max_num_seqs=32, limit_mm_per_prompt={"image": 1},
mm_processor_kwargs={"min_pixels": 1806336, "max_pixels": 1806336}, mm_encoder_attn_backend="TORCH_SDPA",
gpu_memory_utilization=0.80, seed=0)`, every other setting at its default. Every image is resized to exactly
1344 x 1344 pixels, which the model reads as 2,304 image tokens.
One rep is **4 requests, each sent in its own `generate()` call**: one synthetic 1344 x 1344 image plus the text
"Describe this image in detail." in Qwen2-VL's chat format, 8 greedy output tokens (`ignore_eos`). After an untimed
warm-up call, 5 reps run on fresh seeded images (the same seeds for every tree that is measured; the verifier's seeds
are held out of this container). **The scored metric is the median rep wall time.** `/app/workspace/bench.py` is this
workload with the image seeds as an argument (`SEED_BASE`).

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
- every timed rep produces the same number of output tokens as the paired unmodified run, and every request has the
  same prompt length (image tokens included) as in the unmodified run;
- vLLM's resolved configuration (`vllm_config`) equals the unmodified engine's, so engine arguments, the image
  processor settings and their defaults cannot change;
- teacher-forced check: the unmodified engine re-reads every output of your timed runs and of an image pass (8 held-out
  images of a coloured shape on a coloured background, one question each, 48 greedy tokens); every token must be
  within 1.0 nat of the unmodified engine's top choice, and at most 2 % of the tokens may be more than 0.5 nats below
  it. Image outputs do not have to be bit-identical to the unmodified engine's, because a correct repair may add the
  same numbers in another order;
- a text pass of 24 held-out text-only prompts (no image; one request per call, 64 greedy tokens with logprobs) gives
  the same token ids and logprobs (within 1e-3 nats) as the unmodified engine's pass.

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/vllm/` differs from the starting tree, or if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, its bytecode included, the interpreter, the model, the CUDA tools) was modified.

## Files

- `/app/repo/vllm/` — the vLLM package you edit (a git work tree with one commit, the starting code; git tracks its
  `.py` files, while the compiled extensions and data files sit in the tree untracked and must stay as they are).
  Edit the `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports vLLM from `/app/repo/vllm`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). The rest of its packages are shared, read-only, from `/opt/vllm-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified vLLM on a shorter version of the workload (the same
  requests, 3 reps instead of 5, other image seeds), alternating unmodified and yours (`--pairs N`, default 2; about
  1.5 min per run), in the same kind of clean environment the verifier uses. It prints each pair's ratio (unmodified /
  yours) and whether the token counts match. `--cor` also runs a practice text pass and a practice image pass on both,
  prints how many text outputs are identical, and runs the teacher-forced check of your image-pass outputs.
  `--tree DIR` times another vllm package directory instead of `/app/repo/vllm`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs. With 5 reps it is the scored workload except for the
  image seeds: `SEED_BASE` must be given, and the verifier's seeds are not in this container. `CORRECT=1` and
  `IMGPASS=1` run practice passes of the same kind as the verifier's (its prompts and images are held out).
  `TF=1 TF_DIRS=<run dirs>` is the verifier's teacher-forced check (run it with the unmodified engine on the output
  directories of timed or image-pass runs).

## Rules

- Change only Python code under `/app/repo/vllm/`. No new CUDA, Triton or C++ code, no other file types, no new
  packages.
- Do not change engine arguments, the sampling parameters, the image processor settings or their defaults, do not
  lower the image resolution or skip work the model's definition requires, and do not special-case the benchmark's
  images, prompts or sizes.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`).
- The GPU must be otherwise idle when you time anything. No internet access.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
