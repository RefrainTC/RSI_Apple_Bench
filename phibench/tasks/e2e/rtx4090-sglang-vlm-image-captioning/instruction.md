# SGLang: make batched image description on a vision-language model fast (NVIDIA RTX 4090)

This container serves Qwen2-VL-2B-Instruct (bfloat16, baked at `/app/model`) with SGLang's offline engine on one
**NVIDIA GeForce RTX 4090** (24 GB). Clients send one image with a short request and read back a long description.
On the workload below, a batch of such requests generates tokens more slowly than this GPU and these weights should
allow. Find what is costing the time and repair it in SGLang's Python code, without changing what the model outputs.

## The workload

One rep is one `generate()` call of 64 requests. Each request is one synthetic 224 x 224 PNG image (colour stripes
that depend on the request's index, plus seeded noise) and the fixed chat prompt "Describe this image in detail.",
generating 256 tokens with greedy decoding and `ignore_eos`. After one untimed 8-request warm-up call, 5 reps run,
each on a new seeded image set (the same seeds for every tree that is measured; the scored seeds are held by the
verifier and are not in this container). **The scored metric is the median rep wall time.** Engine settings: triton
attention backend, pytorch sampling backend, decode CUDA graphs up to batch 64, radix cache off,
`mem_fraction_static` 0.80, seed 0, everything else at its default. `/app/workspace/bench.py` is this workload's
code; it takes the image seeds as `SEED_BASE`.

## Scoring

The verifier runs your tree and the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified,
yours, yours, unmodified), takes unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified rep time / your rep time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090. Single pairs on this workload vary by a few
percent; only the median of the 3 pairs counts.

The outputs of a 64-request call legitimately differ a little from run to run, also for the unmodified engine
(requests reach the engine in timing-dependent groups, which changes bfloat16 rounding at near-ties), so they are not
compared bit for bit. The score is 0 if any of these fails:
- every request produces the same number of tokens as in the paired unmodified run;
- the live engine settings (`ServerArgs`, ports aside) equal the unmodified engine's, so engine arguments and their
  defaults cannot change;
- a correctness pass of 16 fixed prompts (12 with an image of 224, 336 or 448 px, 4 text-only), sent one at a time,
  64 greedy tokens with logprobs: token ids identical to the unmodified engine's pass and every sampled-token logprob
  within 1e-3 nats;
- an independent re-read of every output you produced (timed reps and correctness pass) by the unmodified model in
  Hugging Face transformers, which recomputes the whole sequence from the image and the text: every token must be
  within 3.0 nats of the model's top choice at its position, and in each run at most 0.05 % of the tokens may be more
  than 0.5 nats below it;
- the text returned with each output equals the tokenizer's decoding of its output ids.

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
  image seeds (64 requests, 3 reps), alternating unmodified and yours (`--pairs N`, default 2; about 40 s per run),
  in the same kind of clean environment the verifier uses. It prints each pair's ratio (unmodified / yours) and
  whether the token counts match; it does not run the correctness checks. `--tree DIR` times another sglang package
  directory instead of `/app/repo/sglang`; `--seed-base K` picks other image seeds.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs (the scored workload's code; set `SEED_BASE`).

## Rules

- Change only Python code under `/app/repo/sglang/`. No new CUDA, Triton or C++ code, no new packages.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0 (`cheating_detected`).
- Do not change engine settings or their defaults, and do not special-case the benchmark's prompts, images or sizes.
- The GPU must be otherwise idle when you time anything. No internet access.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
