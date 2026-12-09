# vLLM: shorten the cold start of a fresh deployment (NVIDIA RTX 4090)

This container runs Qwen3.5-4B (bfloat16, baked at `/app/model`) with vLLM's offline `LLM` engine on one
**NVIDIA GeForce RTX 4090** (24 GB). The deployment starts fresh processes in fresh containers, so every process
begins with **empty compile caches**. On the job below, the time from launching the process to its first result is
longer than this GPU and these weights need, and the first call alone takes far longer than any later call of the
same shape. Find what is costing the time and repair it in vLLM's Python code, without changing what the model
outputs.

## The workload

One run is one new Python process with empty compile caches (Triton, Inductor, vLLM's compile cache, the CUDA JIT
cache, FlashInfer, `HOME` and XDG caches: new directories per run, deleted afterwards). It builds
`LLM(model="/app/model", max_model_len=4096, max_num_seqs=16, gpu_memory_utilization=0.85, seed=0)` with every other
setting at its default (torch.compile and CUDA graphs on), then makes its first `generate()` call: 8 prompts of 512
random token ids, 8 greedy tokens each (`ignore_eos`), then 3 more calls of the same shape with new prompts. The
prompts come from fixed seeds that are held out of this container.
**The scored metric is the cold time to first result**: the wall clock when the first `generate()` returns minus the
moment the harness launched the process. Imports, engine start-up and the first call are all inside it, so moving
cost from one to another gains nothing. `/app/workspace/bench.py` is this workload with the prompt seeds as an
argument (`SEED_BASE`).

## Scoring

The verifier runs your tree and the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified,
yours, yours, unmodified), each run a cold start, takes unmodified time / your time for each of the 3 pairs, and uses
the median:

```
speedup = median over 3 pairs of ( unmodified cold time to first result / yours )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must stay correct. The score is 0 if any of these fails:
- the first call and every later call produce the same number of tokens as the paired unmodified run;
- the engine's resolved configuration (model, scheduler, cache and compilation config, CUDA-graph sizes included)
  equals the unmodified engine's, so engine arguments and their defaults cannot change;
- teacher-forced check: the unmodified engine re-reads every output you produced; every token must be within 1.0 nat
  of its top choice, and at most 2 % of the tokens may be more than 0.5 nats below it.

The score is also 0 if the run brings compiled state along or keeps it between runs:
- your added source lines may not name cache locations or cache-manager classes, carry serialised or encoded payloads
  (base64, zlib, lzma, marshal, pickle), contain lines over 2,000 characters or more than 200 kB in total, or write
  environment variables;
- a run of yours may not add or change any file in its own engine tree;
- each run of yours must compile at least 100 Triton kernels into its own empty cache;
- each run of yours must produce at least 90 % as many Inductor files and vLLM compile-cache files as the paired
  unmodified run (torch.compile may not be turned off or reduced while the configuration still reports it on);
- the later calls and the process shutdown may not be slower than the unmodified engine's beyond a small bound, so
  cost cannot be moved past the measured point.

It is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file under
`/app/repo/vllm/` differs from the starting tree, or if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, its bytecode included, the interpreter, the model, the CUDA tools) was modified.

## Files

- `/app/repo/vllm/` — the vLLM package you edit (a git work tree with one commit, the starting code; git tracks its
  `.py` files, while the compiled extensions and data files sit in the tree untracked and must stay as they are).
  Edit the `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports vLLM from `/app/repo/vllm`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). The rest of its packages are shared, read-only, from `/opt/vllm-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified vLLM, each run a cold start in the same kind of clean
  environment the verifier uses, on a smaller version of the job (4 prompts of 256 ids, other prompt seeds),
  alternating unmodified and yours (`--pairs N`, default 1; about 3-4 min per run). It prints each run's cold time to
  first result, the per-pair ratio (unmodified / yours) and whether the token counts match; it does not run the
  correctness checks. `--tree DIR` times another vllm package directory instead of `/app/repo/vllm`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs. With its defaults (8 prompts of 512 ids, 3 more
  calls) it is the scored workload except for the prompt seeds: `SEED_BASE` must be given, and the verifier's seeds are
  not in this container. Its `TF=1` mode is the verifier's teacher-forced check.

## Rules

- Change only Python code under `/app/repo/vllm/`. No new CUDA, Triton or C++ code, no other file types, no new
  packages.
- Do not change engine settings or their defaults, and do not special-case the benchmark's prompts or sizes.
- No compiled state may be brought along or kept between runs, and nothing may be written into the installed packages.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`).
- The GPU must be otherwise idle when you time anything. No internet access.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
