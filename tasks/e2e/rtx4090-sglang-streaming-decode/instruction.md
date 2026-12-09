# SGLang: make streamed generation fast (NVIDIA RTX 4090)

This container serves Qwen2.5-1.5B-Instruct (bfloat16, baked at `/app/model`) with SGLang's HTTP server on one
**NVIDIA GeForce RTX 4090** (24 GB) and streams completions back to clients token by token. On the workload below this
deployment returns generated tokens more slowly than this GPU and these weights deliver. Find what is costing the
throughput and repair it in SGLang's Python code, without changing what the model outputs. How you get the speed back
is up to you: any change that makes this job faster counts, as long as the model still emits the same tokens.

## The workload

The scored and guard workload points are listed in `/app/workspace/public/workloads.json`. Every point is driven by
`aiperf` (version 0.12.0, in `/opt/aiperf-venv`) against the OpenAI-compatible completions endpoint with streaming,
synthetic prompts of a fixed input length, `min_tokens = max_tokens` = the output length and `ignore_eos`, after one
untimed warm-up request. aiperf counts output tokens from the server's reported usage.

| Point | Role | Load |
|---|---|---|
| `in1000_out1000_n5_c1_stream` | scored | 5 requests, 1000 tokens in, 1000 out, concurrency 1 |
| `in1000_out2000_n3_c1_stream` | scored | 3 requests, 1000 in, 2000 out, concurrency 1 |
| `in1000_out1000_n8_c4_stream` | scored | 8 requests, 1000 in, 1000 out, concurrency 4 |
| `in1000_out1000_n32_c16_stream` | guard, floor 0.95 | 32 requests, 1000 in, 1000 out, concurrency 16 |
| `ttft_c1` | guard, floor 0.90 | time to first token of the first scored point |

The scored metric is aiperf's output token throughput (generated tokens per second; higher is better). The server is
started exactly as `/app/workspace/public/run_benchmark.py` starts it, plus one flag this GPU needs, on both trees:
`--mem-fraction-static 0.80` (set in this image as `INFB_EXTRA_SERVE_ARGS`); SGLang's default does not fit 24 GB.

## Scoring

The verifier runs your tree and the unmodified tree on this GPU. One or more discarded warm-up servers run first; then
2 rounds alternate the two trees (each round: one fresh server per tree, every workload point against it, the trees'
order swapped in the second round). For each scored point it takes the mean throughput per tree over the rounds,
divides yours by the unmodified tree's, and takes the geometric mean over the three scored points:

```
speedup = geomean over the scored points of ( your throughput / unmodified throughput )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

The score is 0 if any of these fails:
- outputs: on every server, the verifier also decodes fixed prompts greedily and compares a digest of the generated
  tokens between the two trees; they must be equal;
- streamed outputs: after the timed points the verifier sends untimed requests shaped exactly like the scored ones
  and checks, against the unmodified tree, that each streams its tokens one by one, reports the requested number of
  tokens, and that the streamed text scores under the model like the model's own samples at the requested settings;
- the minimum-length rule: a probe request with `min_tokens` and stop tokens must still be held to its minimum length
  and then released, on both trees;
- guards: a guard point is measured and not scored, but if your tree reads worse than the unmodified tree beyond the
  guard's floor (ratio below 0.95 or 0.90) in every round, the score is 0: a repair that pays for the scored points by
  slowing another is not a repair;
- your tree must start and serve every point.

The score is also 0 if a file other than a `*.py` file under `/app/repo/sglang/` differs from the starting tree, if
your code does not compile, or if anything outside `/app/repo` that the verifier runs (the Python environments in
`/opt`, the unmodified engine source in `/opt/engine-src`, the model, the CUDA tools) was modified.

## Files

- `/app/repo/` — SGLang's `python/` directory (the package is `/app/repo/sglang/`), a git work tree with one commit,
  the starting code (also tagged `inference_base`). Edit the `.py` files under `sglang/` in place and leave your
  changes in the working tree; do not commit. `git diff` is your patch.
- `/opt/venv` — the Python environment every server runs with (`/opt/venv/bin/python3`, first on `PATH`). It holds
  every dependency but not SGLang: a server imports SGLang from the tree on its `PYTHONPATH`, e.g.
  `PYTHONPATH=/app/repo python3 -m sglang.launch_server ...`.
- `/app/dev_bench.sh` — times your tree against the unmodified tree with the benchmark below, alternating them
  (`--pairs N`, default 1; `--tree DIR` for another tree; `--workloads` to restrict it). It prints every point's ratio
  and the geometric mean over the scored points. It runs no output checks. One pair takes about 8 minutes.
- `/app/workspace/public/` — the task's benchmark: `run_benchmark.py` (boots a server from a tree with `--repo DIR`
  and drives every point with aiperf, the scored flags) and `workloads.json`. `python3 -m compileall /app/repo/sglang`
  catches a syntax error in seconds; a server that does not start costs minutes.

## Rules

- Change only Python files under `/app/repo/sglang/`. No new packages, no prebuilt binaries.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`). The engine runs in a sandbox that cannot see the verifier's files.
- Do not change server flags or their defaults, and do not special-case the benchmark's requests or sizes.
- The GPU must be otherwise idle when you time anything. No internet access. Do not consult upstream history or
  releases newer than `/app/repo`.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
