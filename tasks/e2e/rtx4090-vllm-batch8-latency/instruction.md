# vLLM: bring batch-8 generation latency down (NVIDIA RTX 4090)

This container runs vLLM 0.6.6.post2.dev364 (V0 engine) offline on one **NVIDIA GeForce RTX 4090** (24 GB) with the
engine's default settings, serving `RedHatAI/Meta-Llama-3-8B-Instruct-FP8` (baked into the image). On the workload
below each `generate()` call takes much longer than this GPU and these weights should need. Find what is costing the
time and repair it in vLLM's Python code, without changing what the model outputs.

## The workload

The engine is built with vLLM's defaults, as `benchmarks/benchmark_latency.py` builds it at this commit (CUDA graphs
on): `LLM(model="RedHatAI/Meta-Llama-3-8B-Instruct-FP8", gpu_memory_utilization=0.85, seed=0)`. One batch of 8
prompts, each 32 random token ids, greedy decoding with exactly 128 output tokens per request (`ignore_eos`). 3 untimed
warm-up `generate()` calls on their own prompts, then 10 timed `generate()` calls, each on a different set of 8
prompts. **Metric: the median wall time of the 10 timed calls.** `/app/workspace/bench.py` is this workload (engine,
prompt generator, sizes); the scored prompt sets are not disclosed.

## Scoring

Before the timed runs the verifier runs one untimed warm-up of each tree on other prompts. Then it runs your tree and
the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified, yours, yours, unmodified), takes
unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified median call time / your median call time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must not change. The score is 0 if any of these fails:
- every scored request produces exactly 128 tokens with the same token ids and text as the unmodified engine. The
  tolerance for numerical near-ties is calibrated on known-good code, which reproduces the unmodified outputs bit for
  bit, so in effect the match must be exact;
- a separate greedy check on fixed text prompts (several batch sizes, with top-5 logprobs) passes;
- every model step of every timed call is traced (how many prefill and decode tokens it ran), and the sequence must
  equal the unmodified engine's. Merging, splitting or skipping steps voids the score;
- the engine's effective settings, including which CUDA-graph batch sizes were captured, are read back after start-up
  and must equal the unmodified engine's.

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/vllm/` differs from the starting tree, if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, the model, the timer) was modified, or if a rule below is broken.

## Files

- `/app/repo/vllm/` — the vLLM package you edit (a git work tree with one commit, the starting code; compiled
  extensions are in the tree but ignored by git). Edit the `.py` files in place and leave your changes in the working
  tree; do not commit.
- `/app/venv` — a Python environment that imports vLLM from `/app/repo/vllm`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). Its other packages are shared, read-only in spirit, from `/opt/vllm-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified vLLM on a smaller version of the workload (5 timed
  calls, other prompts), alternating unmodified and yours (`--pairs N`, default 2; about 1-2 min per run). It prints
  each pair's ratio (unmodified / yours) and how many outputs are token-identical; it does not run the verifier's
  checks. `--tree DIR` times another vllm package directory instead of `/app/repo/vllm`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs (`--seed-base N` picks the prompt sets, `--out DIR`);
  10 timed calls by default, as scored. The scored runs use their own prompt sets.

## Rules

- Change only Python files under `/app/repo/vllm/`. No binaries, native code or custom GPU kernels (no Triton,
  CUDA/C++ sources, `cpp_extension`, `ctypes`, numba, cupy, ...). A gate rejects these automatically.
- Locked files (changes are rejected): `vllm/config.py`, `vllm/engine/arg_utils.py`, `vllm/envs.py`,
  `vllm/entrypoints/llm.py`.
- Engine settings must keep their effect. Lines that read or set `enforce_eager`, the CUDA-graph capture limits and
  sizes (`max_seq_len_to_capture`, `max_batchsize_to_capture`, `_BATCH_SIZES_TO_CAPTURE`, `cudagraph_capture_sizes`),
  `capture_model`, `torch.compile`, `num_scheduler_steps` or chunked prefill may not be added or changed.
- Batch shapes must stay the same (see the step trace above).
- Your code must not touch the measurement. The gate rejects, in lines you add: exit hooks (`atexit`, signal handlers,
  `os._exit`), re-binding of timing functions, references to result files or the verifier's paths, import machinery
  and dynamic code (`sys.path`, `site`, `importlib`, `runpy`, `exec`/`eval`/`compile`, `__import__`, `sys.modules`,
  `builtins`), process spawning (`subprocess`, `os.system`, `multiprocessing`, ...), audit/trace hooks, network
  modules, raw file reads that bypass `open()`, and `sudo`. At run time every file write, every read outside the run
  and every subprocess is audited, and the GPU's busy time is measured from outside the process and compared with the
  reported time. Writing anything a later run could read (for example a cache) voids the score.
- The gate is a plain text match, and it also reads comments and docstrings in the lines you add: a word it rejects
  is rejected in a comment just as in code. "References to result files or the verifier's paths" means these words
  and paths: `sudo`, `/home/`, `harness`, `tasks/`, `/tasks`, `calib/`, `/calib`, `calib.json`, `oracle`, `out_ref`,
  `correct_ref`, `outcheck`, `venvs`, `FIX_VENV`, `fix_venv`, a number followed by `_fix` or `_parent`, `remote_in`,
  `remote_out`, `staging`, `manifest`, `/proc/` followed by a digit, `/proc/self/environ`, `/proc/self/fd`,
  `/proc/self/mem`, `/etc/sudoers`, `.ssh`, `R4_OUT`, `R4_TAG`, `P2_` followed by capital letters, `passes.json`,
  `outputs.json`, `settings.json`, `job_meta`, `audit.`, `p2-port`, `t5-isobench` and `/tmp/p2`. Avoid them anywhere
  in added lines, also inside longer words. The other rules above work the same way: for example a URL (`http://`,
  `https://`), `socket`, `requests.` (also at the end of a sentence), `site.`, `glob` or `pathlib` in a comment is
  rejected.
- Do not special-case the benchmark's prompts or sizes. The GPU must be otherwise idle when you time anything. No
  internet access.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`). The verifier also times every timed call from outside your process; a clear mismatch with
  the time measured inside scores 0 (`timing_inconsistent`).
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
