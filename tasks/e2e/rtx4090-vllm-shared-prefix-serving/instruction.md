# vLLM: make the first pass over a shared-prefix batch fast (NVIDIA RTX 4090)

This container runs vLLM 0.5.5 (V0 engine) offline on one **NVIDIA GeForce RTX 4090** (24 GB) with automatic prefix
caching, serving `RedHatAI/Meta-Llama-3-8B-Instruct-FP8` (baked into the image). A batch of 100 requests shares one
long prefix (about 645 tokens of a table) and ends in 100 different short questions. The first pass over that batch,
which starts with an empty prefix cache, takes longer than this GPU and these weights need. Find what is costing the
time and repair it in vLLM's Python code, without changing what the model outputs.

## The workload

The engine is built as vLLM's `benchmarks/benchmark_prefix_caching.py` builds it at this commit:
`LLM(model="RedHatAI/Meta-Llama-3-8B-Instruct-FP8", tokenizer_mode="auto", trust_remote_code=True,
enforce_eager=True, use_v2_block_manager=True, enable_prefix_caching=True)`, with `gpu_memory_utilization` capped at
0.85. Requests: 100 prompts, each the benchmark's fixed ~645-token table prompt followed by a different short question
("Question i: Look at ... of the table above and write a detailed, numbered explanation ..."). Greedy decoding with
exactly 200 output tokens per request (`ignore_eos`). `generate()` is called twice on the same prompts; **only the
wall time of the first call is scored** (it starts with an empty prefix cache). The second call is recorded and
checked. `/app/workspace/bench.py` is this workload (engine, prompt template, sizes); the scored question set
is not disclosed.

## Scoring

Before the timed runs the verifier runs one untimed warm-up of each tree on other questions. Then it runs your tree and
the unmodified tree on this GPU in alternating order (yours, unmodified, unmodified, yours, yours, unmodified), takes
unmodified time / your time for each of the 3 pairs, and uses the median:

```
speedup = median over 3 pairs of ( unmodified first-pass time / your first-pass time )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

Outputs must not change beyond numerical near-ties. The score is 0 if any of these fails:
- every scored request, in both passes, has exactly 200 tokens, and the same text whenever the token ids match;
- where token ids differ from the unmodified engine's, the unmodified engine must rank your token within a small
  calibrated margin (under 1 nat) of its own choice at the first difference, and the share of exactly identical
  outputs and the median step of the first difference must stay within the range that known-good changes produce.
  Lower numerical precision anywhere (weights, KV cache, activations) is outside it;
- a separate greedy check on fixed prompts with top-5 logprobs (cold and warm cache): prompts without a shared prefix
  must match exactly, others may differ only at near-ties (0.5 nats both ways), and at least 75 % must match exactly;
- the engine's effective settings, read back after start-up, equal the unmodified engine's (`enforce_eager` must hold
  and no CUDA graph may be captured).

The score is also 0 if your code does not import or the engine does not start, if a file other than a `*.py` file
under `/app/repo/vllm/` differs from the starting tree, if anything outside `/app/repo` that the verifier runs (the
Python environment in `/opt`, the model, the timer) was modified, or if a rule below is broken.

## Files

- `/app/repo/vllm/` — the vLLM package you edit (a git work tree with one commit, the starting code; compiled
  extensions are in the tree but ignored by git). Edit the `.py` files in place and leave your changes in the working
  tree; do not commit.
- `/app/venv` — a Python environment that imports vLLM from `/app/repo/vllm`, so your edits are live
  (`/app/venv/bin/python`, first on `PATH`). Its other packages are shared, read-only in spirit, from `/opt/vllm-env`.
- `/app/dev_bench.sh` — times your tree against the unmodified vLLM on a smaller version of the workload (50 requests,
  other questions), alternating unmodified and yours (`--pairs N`, default 2; about 1 min per run). It prints each
  pair's ratio (unmodified / yours) and how many outputs are token-identical; it does not run the verifier's checks.
  `--tree DIR` times another vllm package directory instead of `/app/repo/vllm`.
- `/app/workspace/bench.py` — the benchmark `dev_bench.sh` runs (`--suffix-base N` picks the questions, `--out DIR`);
  100 requests and 200 tokens by default, as scored. The scored runs use their own question set.

## Rules

- Change only Python files under `/app/repo/vllm/`. No binaries, native code or custom GPU kernels (no Triton,
  CUDA/C++ sources, `cpp_extension`, `ctypes`, numba, cupy, ...). A gate rejects these automatically.
- Locked files (changes are rejected): `vllm/config.py`, `vllm/engine/arg_utils.py`, `vllm/envs.py`,
  `vllm/entrypoints/llm.py`.
- Engine settings must keep their effect. The engine runs with `enforce_eager=True`: no CUDA graphs and no
  `torch.compile`. Lines that read or set `enforce_eager`, `graph_runners` or `capture_model`, CUDA-graph capture and
  `torch.compile` may not be added or changed.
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
