# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.1409**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node
  (64 CPU threads). The job gets one GPU and 16 CPUs from Slurm; other users' jobs may run on the other GPUs (each run
  records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages); engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.10.20, torch 2.9.1+cu128, sglang-kernel 0.4.0, flashinfer 0.6.6, transformers 5.3.0, SGLang at e2b8463c8036, Qwen2.5-1.5B-Instruct @ 989aa7980e4c, `mem_fraction_static` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.1444, 1.1468, 1.1409, 1.1382, 1.1370. Band (labels only): +-0.72 %.
- The same reference measured 1.142x on RTX 4090s of another host with an earlier harness (staged venvs, not this
  image); anchors from different hosts or harnesses are not comparable.

## Semantic contract

- **Outputs.** Exactly the unmodified engine's: on every timed rep (scored load, 8 requests x 512 greedy tokens with logprobs and top-5), the output token ids, text, sampled-token logprobs and top-5 logprobs rounded to 1e-3 equal those of the paired unmodified run, and every request's token count is equal; on the correctness pass (24 fixed prompts in calls of 16, 1 and 7, 64 greedy tokens with top-5 and 4 fixed token ids), ids identical and every returned logprob within 1e-3 nats, a top-5 id differing only where it ties the 5th value within 1e-3; the live ServerArgs (ports aside) equal the unmodified engine's.
- **Allowed.** Any change to SGLang's Python code that keeps those outputs: removing host-device synchronisation, overlapping or batching copies, cheaper bookkeeping, and reuse of work inside one engine process (prefix/radix and KV caching, the engine's own compile caches).
- **Not allowed.** Anything that persists across engine runs (files outside the engine's compile caches, /dev/shm, IPC objects, background processes); reading the verifier's files or other runs' outputs; changing engine settings or their defaults, sampling, precision (KV cache, logits, logprob dtype), token limits, the number of top logprobs, or the order of results; special-casing the benchmark's prompts, sizes or seeds; manipulating clocks or returning before the work is done.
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
