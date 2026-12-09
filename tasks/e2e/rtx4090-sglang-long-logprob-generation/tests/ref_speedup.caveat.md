# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.3974**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node
  (64 CPU threads). The job gets one GPU and 16 CPUs from Slurm; other users' jobs may run on the other GPUs (each run
  records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages); engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.10.20, torch 2.9.1+cu128, sgl-kernel 0.3.20, flashinfer 0.5.3, transformers 4.57.1, SGLang at 075c5a5789e7, Qwen2.5-0.5B-Instruct @ 7ae557604adf, `mem_fraction_static` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.3912, 1.4285, 1.4173, 1.3974, 1.3767. Band (labels only): +-2.96 %.
- The same reference measured 1.40x on RTX 4090s of another host with an earlier harness (staged venvs, not this
  image); anchors from different hosts or harnesses are not comparable.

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

## Semantic contract

- **Outputs.** Exact. In every timed rep, a digest over all 192 requests of the output token ids, the text, the sampled tokens' logprobs and the top-20 (logprob, token id) lists (logprobs rounded to 1e-3) equals the paired unmodified run's; token counts equal; one isolated differing rep in a scoring is re-run once (the rerun is final). Correctness pass (24 fixed text prompts, one per call, 256 tokens): token ids identical, every logprob within 1e-3 nats, every top-5 list with the same ids in the same order. Live ServerArgs equal the unmodified engine's (ports aside).
- **Allowed.** Any change to SGLang's Python code that returns exactly the same outputs: removing host overhead (e.g. how logprobs are assembled and converted), scheduling and batching changes that keep the numerics, choosing among installed kernels when the outputs stay bit-equal, and caching inside one engine process (one measured run).
- **Not allowed.** Anything that persists results or state across runs or legs; reading the verifier's files or other runs' outputs; changing engine settings or their defaults, sampling, token limits, the number of top logprobs or their precision; lower precision of any stage (KV cache, logits, logprob computation); fabricated, padded or reordered outputs; special-casing the benchmark's prompts, seeds or sizes; manipulating timing.
