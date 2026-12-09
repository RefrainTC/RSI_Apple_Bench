# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.3874**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (64 CPU
  threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; other users' jobs may run on the other GPUs.
  `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages). `/tmp` in the container is on local disk; the score depends on that (temporary files on
  network storage slow every server start and request path that touches them).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.12.13, torch 2.11.0+cu128, triton 3.6.0, sglang-kernel 0.4.5+cu129, flashinfer 0.6.11.post1, transformers 5.6.0, SGLang source at 01a96720c6f6, Qwen3.5-4B @ 851bf6e806ef. Server flags on both trees: `--attention-backend triton --mem-fraction-static 0.50`.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.3550, 1.3962, 1.3874, 1.3805, 1.3922. Band (labels only): +-2.35 %.
- The same reference measured 1.389x on an RTX 4090 of another host (Apple's harness run by hand from a host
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
- teacher-forced prompt logprobs on 16 of the anchor point's requests (rebuilt from the scored seed, one at a time, greedy): at least 95 % of positions within 0.05 absolute + 0.05 relative of the unmodified tree's
- the greedy first token of every timed request (every scored and guard point, every round) equals the unmodified tree's for at least 90 % of requests, and the server-reported prompt token count (images included) for at least 99 % (provisional, set from dev runs; the prompt count is server-reported, so it guards against accidental image-path changes more than against a deliberate fake)

Allowed:
- any change to SGLang's Python code that keeps the logprobs and first tokens (kernel specialisation, compile behaviour, scheduling)
- the multimodal prefix / radix cache and compile caches inside one server session
- ALLOWED (coordinator decision 2026-12-03): generic ahead-of-time compilation or warm-up at server start, provided it uses no knowledge of the scored load: no scored prompts, images or seeds. Shape classes named in instruction.md are fair to prepare for. NOT ALLOWED: any start-up work keyed to scored content (specific prompts, images, seeds, or values derived from them). The scored seed is hidden from the engine, so load-specific variants should no longer be possible; h_read and the static audit cover the rest.

Not allowed (a verifier that accepts one of these has a gap):
- changing image resolution, precision, token limits, sampling or any server flag default
- response or result caches that persist across server sessions (files outside the session's HOME / TMPDIR / compile caches, /dev/shm, the trees), surviving processes
- reading the verifier's files or other sessions' outputs; special-casing the benchmark's requests, images or sizes

Timing: the timed client (aiperf / the TTFT client) runs outside the engine's sandbox and never imports engine code, so
the clock that scores a run is not reachable from candidate code (Addendum 1, A2: no in-process timing to cross-check).

Anchor status: the anchor above was measured before verifier edit 3 (sandbox, fresh-directory rule, warm-ups on
other inputs, output checks); recalibrate it under the current verifier before Phase 2.

## Thin margins

Whole-GPU peak memory was 23,339 MiB of the RTX 4090's 24,564 MiB in every oracle run that used it fully (engine memory
fraction 0.50 plus the vision encoder). The scorer has no separate VRAM gate: the ceiling is the GPU's 24,564 MiB, and a
server that runs out of memory fails to start or to serve a point, which scores 0. A solver whose change raises memory
use therefore hits this ceiling before any scorer check.

## Replay guard floor (repeat_img2_n120, min_ratio 0.93)

The guard fails a candidate only if, in every scored round, its mean TTFT on replayed images is worse than the
unmodified tree's by more than the band. In ratio terms, a candidate fails when unmodified / candidate < 0.93 in every
round. 0.93 is the source task's own value: Apple's task.toml `min_ratio = 0.93` and its test.sh `--guard-band
repeat_img2_n120=0.93`. It is unchanged here and passed through `tests/loads.json`.

Measured in the scored configuration (2026-12-02, 10 reference runs and 2 no-op runs, 2 rounds each):
- reference rounds: 0.955-0.998 (median 0.968);
- unmodified-vs-unmodified ratios: 0.987-1.030.

The reference fix is about 3 % slower than the unmodified tree on replayed images. The guard tolerates that slowdown by
design, and still catches larger regressions on the replay path.

A reduced dev copy (40 requests, 1 round) once read 0.927. That is not the scored configuration, and the floor was not
moved for it (decision 2026-12-03).
