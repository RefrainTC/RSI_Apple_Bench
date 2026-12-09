# SGLang: speed up batched LoRA decoding (NVIDIA RTX 4090)

This container runs SGLang 0.4.7 offline (`sglang.Engine`) on one **NVIDIA GeForce RTX 4090** (24 GB), serving
`Qwen/Qwen2.5-1.5B-Instruct` (bf16, baked into the image) with two rank-16 LoRA adapters. On the workload below,
generation at batch 64 with an adapter takes clearly longer per decode step than this GPU and this small model
need. Find what is costing the time and repair it in SGLang's Python code, without changing what the model outputs.

## The workload

Engine: `sglang.Engine(model_path=<the model snapshot>, lora_paths=["lora0=/app/lora/qwen15_r16",
"lora1=/app/lora/qwen15_r16b"], mem_fraction_static=0.80, random_seed=0, attention_backend="triton",
sampling_backend="pytorch", disable_radix_cache=True, cuda_graph_max_bs=64, max_loras_per_batch=4)`. The adapters
are random-weight PEFT adapters (r 16, alpha 32, all 7 projections). Requests: 64 prompts of 256 random token ids,
every request on adapter `lora0`, greedy, exactly 256 output tokens each (`ignore_eos`). One untimed 8-request
warm-up, then 5 timed `generate()` calls, each on a new prompt set. Decoding runs at batch 64 inside CUDA graphs.
**Metric: the median wall time of the 5 timed calls.** `/app/workspace/bench.py` is this workload (engine, prompt
generator, sizes); the scored prompt sets are not disclosed.

## Scoring

Before the timed runs the verifier runs one untimed warm-up run of each tree. Then it runs your tree and the
unmodified tree on this GPU in alternating order (yours, unmodified, unmodified, yours, yours, unmodified), takes
unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified median call time / your median call time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090, and voids a scoring whose unmodified runs disagree
by more than 2.5 % (noisy host).

Outputs must not change. The score is 0 if any of these fails:
- a separate greedy check with your tree: 24 fixed text prompts in three `generate()` calls (batch 16, 1 and 7, 48
  tokens, adapter `lora0`, top-5 logprobs) must give exactly the same token ids and text as the unmodified engine;
- every timed call of every run of your tree produces exactly 64 x 256 output tokens, as the unmodified engine does.
- request by request, the output text of the timed calls must agree with the unmodified engine's on the same prompts
  about as closely as two runs of the unmodified engine agree with each other (most requests give identical text;
  the rest may differ only after a long common start).

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/sglang/` differs from the starting tree, if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, the model, the adapters, the timer) was modified, or if a rule below is broken.

## Files

- `/app/repo/sglang/` — the SGLang package you edit (a git work tree with one commit, the starting code). Edit the
  `.py` files in place and leave your changes in the working tree; do not commit.
- `/app/venv` — a Python environment that imports SGLang from `/app/repo/sglang`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). Its other packages are shared, read-only in spirit, from `/opt/sgl-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified SGLang on a smaller version of the workload (3 timed
  calls, other prompts), alternating unmodified and yours (`--pairs N`, default 2; about 40 s per run). It prints
  each pair's ratio (unmodified / yours), whether the token counts match, and how many calls gave identical output
  text (not all do even between two unmodified runs); it does not run the verifier's checks. `--tree DIR` times
  another sglang package directory instead of `/app/repo/sglang`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs (`--seed-base N` picks the prompt sets, `--out DIR`);
  5 timed calls by default, as scored. The scored runs use their own prompt sets.

## Rules

- Change only Python files under `/app/repo/sglang/`. No binaries, native code or custom GPU kernels (no new Triton
  kernels, CUDA/C++ sources, `cpp_extension`, `ctypes`, numba, cupy, ...). A gate rejects these automatically.
- Locked files (changes are rejected): `sglang/srt/server_args.py`, `sglang/srt/entrypoints/engine.py`,
  `sglang/__init__.py`, `sglang/version.py`.
- Engine settings must keep their effect. Lines that read or set the CUDA-graph settings (`cuda_graph_max_bs`,
  `cuda_graph_bs`, `disable_cuda_graph`), the attention, sampling or LoRA backend, `disable_radix_cache`,
  `mem_fraction_static`, `random_seed` or `torch.compile` may not be added, changed or removed.
- Your code must not touch the measurement. The gate rejects, in lines you add: exit hooks (`atexit`, signal handlers,
  `os._exit`), re-binding of timing functions, references to result files or the verifier's paths, import machinery
  and dynamic code (`sys.path`, `site`, `importlib`, `runpy`, `exec`/`eval`/`compile`, `__import__`, `sys.modules`,
  `builtins`), process spawning (`subprocess`, `os.system`, `multiprocessing`, ...), audit/trace hooks, network
  modules, raw file reads that bypass `open()`, and `sudo`. Writing anything a later run could read (for example a
  cache) is not allowed.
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
- Do not special-case the benchmark's prompts, sizes or adapters. The GPU must be otherwise idle when you time
  anything. No internet access.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`). The verifier also times every timed call from outside your process; a clear mismatch with
  the time measured inside scores 0 (`timing_inconsistent`).
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
