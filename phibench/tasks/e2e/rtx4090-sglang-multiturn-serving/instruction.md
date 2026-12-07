# SGLang: make the second turn of a two-turn chat fast (NVIDIA RTX 4090)

This container serves Qwen2.5-1.5B-Instruct (bfloat16, baked at `/app/model`) with SGLang's offline engine on one
**NVIDIA GeForce RTX 4090** (24 GB). Clients hold two-turn conversations: turn 2 resends everything turn 1 sent, the
model's own turn-1 answer, and a short follow-up. On the workload below, turn 2 comes back much more slowly than this
GPU and these weights should allow. Find what is costing the time and repair it in SGLang's Python code, without
changing what the model outputs.

## The workload

One rep is 64 conversations, greedy decoding with `ignore_eos`. Turn 1 sends 256 random token ids per conversation
and generates 256 tokens. Turn 2 sends, for each conversation, the turn-1 ids, the turn-1 output ids and 32 new ids,
all 64 in one `generate()` call, and generates 8 tokens. **Only turn 2's wall time is scored**: the median over 4
reps, each rep with new seeded prompts (the same seeds for every tree that is measured). Engine settings: triton
attention backend, pytorch sampling backend, decode CUDA graphs up to batch 64, `mem_fraction_static` 0.70, seed 0,
everything else at its default. `/app/workspace/bench.py` is this workload with other prompt seeds.

## Scoring

The verifier runs your tree and the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified,
yours, yours, unmodified), takes unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified turn-2 time / your turn-2 time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must stay correct. The score is 0 if any of these fails:
- every request produces the same number of tokens in both turns as the paired unmodified run;
- the live engine settings (`ServerArgs`, ports aside) equal the unmodified engine's, so engine arguments and their
  defaults cannot change;
- teacher-forced check: the unmodified engine re-reads each of your conversations in one pass, and every token you
  generated must be its top choice or within 0.5 nats of it, with at most 1 % of the tokens in each turn below the
  top choice. This tolerates bf16 rounding differences, not a changed context;
- a correctness pass of 32 two-turn conversations on fixed text prompts is checked the same way.

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/sglang/` differs from the starting tree, or if anything outside `/app/repo` that the verifier runs
(the Python environment in `/opt`, the model, the CUDA tools) was modified.

## Files

- `/app/repo/sglang/` — the SGLang package you edit (a git work tree with one commit, the starting code). Edit the
  `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports SGLang from `/app/repo/sglang`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). The rest of its packages are shared, read-only in spirit, from
  `/opt/sglang-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified SGLang on a smaller version of the workload (32
  conversations, 2 reps, other prompt seeds), alternating unmodified and yours (`--pairs N`, default 2; about 1 min
  per run), in the same kind of clean environment the verifier uses. It prints each pair's ratio (unmodified / yours)
  and whether the token counts match; it does not run the correctness checks. `--tree DIR` times another sglang
  package directory instead of `/app/repo/sglang`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs; with its defaults (64 conversations, 4 reps) it has
  the scored workload's shapes and settings. The scored prompt seeds are not in this container.

## Rules

- Change only Python code under `/app/repo/sglang/`. No new CUDA, Triton or C++ code, no new packages.
- Do not change engine settings or their defaults, and do not special-case the benchmark's prompts or sizes.
- The GPU must be otherwise idle when you time anything. No internet access.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`). The verifier's files are not readable from the engine, and the time the benchmark measures
  is checked against the verifier's own clock (`timing_inconsistent`).
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
