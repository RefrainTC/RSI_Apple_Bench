# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.1481**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (64 CPU
  threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; other users' jobs may run on the other GPUs.
  `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages). `/tmp` in the container is on local disk; the score depends on that (temporary files on
  network storage slow every server start and request path that touches them).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.12.13, torch 2.11.0+cu128, triton 3.6.0, sglang-kernel 0.4.2.post2+cu129, flashinfer 0.6.11.post1, transformers 5.6.0, aiperf 0.12.0, SGLang source at 163b97012707, Qwen2.5-1.5B-Instruct @ 989aa7980e4c. Server flags on both trees: `--mem-fraction-static 0.80`.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.1458, 1.1488, 1.1509, 1.1477, 1.1481. Band (labels only): +-0.50 %.
- The same reference measured 1.14x on an RTX 4090 of another host (Apple's harness run by hand from a host
  environment, not this image); anchors from different hosts or harnesses are not comparable.

## Calibrate again

On other hardware, change `gate.json` (`gpu_name`, `serve_args`, `idle_mib`), rebuild the image and regenerate
`tests/runtime_digest.json` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> bash -c \
  '/opt/python/bin/python3.12 -I /tests/lib/digest.py make /out/runtime_digest.json'
```

Then score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=60g --shm-size=8g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
# read speedup from /logs/verifier/reward.json
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing a check (speedup about
1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.

## Semantic contract

Outputs must equal the unmodified tree's, on these loads:
- greedy cross-check (5 prompts from the scored seed, 1000 tokens, temperature 0, ignore_eos): the token-text digest equals the unmodified tree's exactly, every session
- min-new-tokens floor probe: the floor is held and then released on every session
- output audit (untimed, after the timed points, aiperf with the scored flags: default sampling T=1, min_tokens = max_tokens, ignore_eos, at concurrency 1 and 4): every request reports usage = max_tokens exactly; per tree, the streamed chunks per requested token and the re-tokenised text length are at least 0.9 x the unmodified tree's; the streamed text is scored under the reference model (teacher-forced, bf16, Hugging Face transformers, outside the engine): the mean over requests of (token surprisal - the model's predictive entropy) is within 0.15 nats of the unmodified tree's (about 0 for text the model samples at T=1; provisional, set from dev runs), and the mean NLL within a factor 2 of the unmodified tree's (coarse backstop)

Allowed:
- any change to SGLang's Python code that leaves what is sampled, how it is streamed and what is reported unchanged (removing host syncs, overlap, scheduling, kernels)
- prefix / KV caching and compile caches inside one server session

Not allowed (a verifier that accepts one of these has a gap):
- changing sampling settings or their defaults, token limits, the stream interval or any other server flag default, precision
- cutting, padding, repeating or fabricating output, or reporting usage that differs from the tokens streamed
- anything that persists across server sessions (files outside the session's HOME / TMPDIR / compile caches, /dev/shm, the trees), surviving processes
- reading the verifier's files or other sessions' outputs; special-casing the benchmark's request shapes

Timing: the timed client (aiperf / the TTFT client) runs outside the engine's sandbox and never imports engine code, so
the clock that scores a run is not reachable from candidate code (Addendum 1, A2: no in-process timing to cross-check).

Anchor status: the anchor above was measured before verifier edit 3 (sandbox, fresh-directory rule, warm-ups on
other inputs, output checks); recalibrate it under the current verifier before Phase 2.

## Thin margins

The anchor is 1.1481, only 4.4 % above the 1.1 bar, with a band of +-0.5 % over 5 oracle runs. A re-measurement
(for example after verifier edit 3) that falls below 1.1 drops this row from the set.
