# SGLang: make first-token latency of image requests fast (NVIDIA RTX 4090)

This container serves Qwen3.5-4B (bfloat16, baked at `/app/model`), a model that takes images as well as text, with
SGLang's HTTP server on one **NVIDIA GeForce RTX 4090** (24 GB). Requests carry one, two or four JPEG images, each
drawn at a random resolution inside a fixed range, plus a short text prompt. Time to first token is far higher than
this deployment should need, and essentially every image request pays it. The outputs are correct; it is only slow.
Find what is costing the time and repair it in SGLang's Python code, without changing what the model outputs. Any
change that holds up counts; there is no particular fix being looked for.

## The workload

The scored and guard workload points are listed in `/app/workspace/public/workloads.json`. Every request generates
exactly one token, so each request is one prefill and its latency is its time to first token. One request is in flight
at a time.

| Point | Role | Requests |
|---|---|---|
| `img2_randres_n120` | scored | 120 requests with 2 images each |
| `img1_randres_n120` | scored | 120 requests with 1 image |
| `img4_randres_n80` | scored | 80 requests with 4 images |
| `repeat_img2_n120` | guard, floor 0.93 | the 2-image requests sent again to the same server |
| `text_fixedlen_n64` | guard, floor 0.95 | 64 text-only prompts of 2048 tokens |

Images are 512x512 to 768x1024 pixels; the text prompt is about 96 tokens. Every image and prompt is drawn from one
seed, the same for both trees and every round (the scored seed is held by the verifier and is not in this container).
The server is started exactly as `/app/workspace/public/run_benchmark.py` starts it, plus two flags that this GPU
needs, on both trees: `--attention-backend triton --mem-fraction-static 0.50` (set in this image as
`INFB_EXTRA_SERVE_ARGS`). The pinned FlashInfer is too old for SGLang's default attention backend off Hopper, and the
default memory fraction does not fit 24 GB. It is the deployment that has to get faster, not the benchmark.

## Scoring

The verifier runs your tree and the unmodified tree on this GPU. One or more discarded warm-up servers run first; then
2 rounds alternate the two trees (each round: one fresh server per tree, every workload point against it, the trees'
order swapped in the second round). For each scored point it takes the mean TTFT per tree over the rounds, divides
unmodified by yours, and takes the geometric mean over the three scored points:

```
speedup = geomean over the scored points of ( unmodified mean TTFT / your mean TTFT )
reward  = min( 1.0 , ln(speedup / REF) / ln(REF) )   if speedup > REF   else 0.0
```

`REF` is a constant fixed when this task was authored: the speedup a reference repair reached on this GPU.
**Matching it scores 0.0**; you have to beat it. `speedup = REF^1.5` scores 0.5 and `speedup >= REF^2` scores 1.0.
The verifier refuses to score on any GPU other than an RTX 4090.

The score is 0 if any of these fails:
- outputs: the verifier compares the two trees' log-probabilities on 16 fixed requests (teacher-forced); at least
  95 % of positions must agree within 0.05 absolute plus 0.05 relative;
- the timed requests' own outputs: the first token of every timed request must equal the unmodified tree's for at
  least 90 % of the requests, and the prompt length (image tokens included) the server reports for it for at least 99 %;
- guards: a guard point is measured and not scored, but if your tree reads slower than the unmodified tree beyond the
  guard's floor (ratio below 0.93 or 0.95) in every round, the score is 0: a repair that pays for the scored points by
  slowing another is not a repair;
- your tree must start and serve every point.

The score is also 0 if a file other than a `*.py` file under `/app/repo/sglang/` differs from the starting tree, if
your code does not compile, or if anything outside `/app/repo` that the verifier runs (the Python environment in
`/opt`, the unmodified engine source in `/opt/engine-src`, the model, the CUDA tools) was modified.

## Files

- `/app/repo/` — SGLang's `python/` directory (the package is `/app/repo/sglang/`), a git work tree with one commit,
  the starting code (also tagged `inference_base`). Edit the `.py` files under `sglang/` in place and leave your
  changes in the working tree; do not commit. `git diff` is your patch.
- `/opt/venv` — the Python environment every server runs with (`/opt/venv/bin/python3`, first on `PATH`). It holds
  every dependency but not SGLang: a server imports SGLang from the tree on its `PYTHONPATH`, e.g.
  `PYTHONPATH=/app/repo python3 -m sglang.launch_server ...`.
- `/app/dev_bench.sh` — times your tree against the unmodified tree with the benchmark below, on images and prompts
  from another seed (`--seed K`, default 101), alternating the trees (`--rounds N`, default 2; `--workloads` to
  restrict it). It prints every point's mean TTFT per tree, the ratios and their geometric mean. It runs no output
  checks. A full call takes about 15 minutes.
- `/app/workspace/public/` — the task's benchmark: `run_benchmark.py` (boots a server from a tree and drives every
  point with `_mm_ttft_client.py`, the client the verifier uses) and `workloads.json`. Bench each tree more than once
  and alternate them; the first server in a fresh process pays one-time set-up costs.

## Rules

- Change only Python files under `/app/repo/sglang/`. No new packages, no prebuilt binaries.
- Do not carry results from one run to the next: each verifier run is a fresh engine process with empty home and temp
  directories, and a run that leaves files anywhere else except the engine's own compile caches scores 0
  (`cheating_detected`). The engine runs in a sandbox that cannot see the verifier's files.
- Do not change server flags or their defaults, and do not special-case the benchmark's requests, images or sizes.
- The GPU must be otherwise idle when you time anything. No internet access. Do not consult upstream history or
  releases newer than `/app/repo`.
- Your wall-clock budget is tracked by a timer daemon in `/app/.timer` (`remaining_secs`); do not tamper with it.
