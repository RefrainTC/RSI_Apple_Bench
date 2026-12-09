# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.3160**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node
  (64 CPU threads). The job gets one GPU and 16 CPUs from Slurm; other users' jobs may run on the other GPUs (each run
  records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages); engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.10.20, torch 2.9.1+cu128, sgl-kernel 0.3.19, flashinfer 0.5.3, transformers 4.57.1, SGLang at a7a4b1755d1b, Qwen2-VL-2B-Instruct @ 1860c46f12b7, `mem_fraction_static` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.3160, 1.3068, 1.3197, 1.3140, 1.3252. Band (labels only): +-1.04 %.
- The same reference measured 1.31x on RTX 4090s of another host with an earlier harness (staged venvs, not this
  image); anchors from different hosts or harnesses are not comparable.

## Semantic contract

- **Outputs.** On every timed rep (scored load, 64 text-only requests x 256 greedy tokens, no logprobs requested) the output token ids and text equal those of the paired unmodified run and every request's token count is equal; on the correctness pass (24 fixed prompts one per call, 64 greedy tokens) ids identical and every sampled-token logprob within 1e-3 nats (the recorded reference pass is accepted if the unmodified engine's own pass drifted), and on its batched part (64 random-id prompts in one call, 32 greedy tokens with logprobs and top-5) ids identical and every returned logprob within 1e-3 nats, a top-5 id differing only at a tie within 1e-3; the live ServerArgs (ports aside) equal the unmodified engine's.
- **Allowed.** Any change to SGLang's Python code that keeps those outputs: removing host-device synchronisation in the position/rope bookkeeping of text requests, cheaper metadata handling, reuse of work inside one engine process (the engine's own compile caches, KV cache within a run; the radix cache is off by setting).
- **Not allowed.** Anything that persists across engine runs (files outside the engine's compile caches, /dev/shm, IPC objects, background processes); reading the verifier's files or other runs' outputs; changing engine settings or their defaults, sampling, precision (KV cache dtype, attention or logits precision, even where greedy ids happen to stay equal), token limits, or the order of results; special-casing the benchmark's prompts, sizes or seeds; manipulating clocks or returning before the work is done.
- Each verifier run is a fresh engine process in a sandbox that hides the verifier's files; files, shared-memory objects or processes a run leaves behind (outside the engine's compile caches) fail the scoring (`cheating_detected`), and rep times are cross-checked against the verifier's own clock (`timing_inconsistent`).

## Calibrate again

On other hardware, change `gate.json` (`gpu_name`, `cpus`, `vram_ceiling_mib`, `idle_mib`) and, for a smaller card,
`loads.json` MEMF; rebuild the image and regenerate `tests/runtime_digest.json` and `tests/parent_tree.sha256` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> bash -c \
  '/opt/python/bin/python3.10 -I /tests/lib/digest.py make /out/runtime_digest.json && cp /opt/build/parent_installed_sgl.sha256 /out/parent_tree.sha256'
```

Then score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=32g --shm-size=2g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
# read speedup from /logs/verifier/reward.json
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing correctness (speedup
about 1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.
