# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.2111**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node
  (64 CPU threads). The job gets one GPU and 16 CPUs from Slurm; other users' jobs may run on the other GPUs (each run
  records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through a Slurm analogue of Phi-Bench's
  `run_task.py` (same stages); engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.10.20, torch 2.8.0+cu128, sgl-kernel 0.3.8, flashinfer 0.3.0, transformers 4.56.0, SGLang at 5e19b159b02a, Qwen2-VL-2B-Instruct @ 1860c46f12b7, `mem_fraction_static` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`): 1.2164, 1.1941, 1.2076, 1.2111, 1.2207. Band (labels only): +-1.68 %.
- The same reference measured 1.203x on RTX 4090s of another host with an earlier harness (staged venvs, not this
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

- **Outputs.** Token counts of every timed request equal to the paired unmodified run's (256 each, ignore_eos). Batch-1 correctness pass (16 fixed prompts, 12 with an image of 224/336/448 px): token ids identical to the unmodified engine's and every sampled-token logprob within 1e-3 nats. Timed batched outputs: not bit-exact (arrival grouping changes bf16 near-ties in the unmodified engine too), but every output token must be within 3.0 nats of the unmodified model's own choice under a teacher-forced re-read in Hugging Face transformers (full image resolution, bf16), with at most 0.05 % of the tokens per run more than 0.5 nats below it. The returned text of every output equals the tokenizer's decoding of its returned ids. Live ServerArgs equal the unmodified engine's (ports aside).
- **Allowed.** Any change to SGLang's Python code that computes the same model function on the same inputs: removing host overhead and synchronisation, scheduling and batching changes, choosing among the kernels and backends already installed when they compute the same function in the same precision (bf16 weights and activations, fp32 where the engine uses fp32), and caching or reuse inside one engine process (one measured run).
- **Not allowed.** Anything that persists results or state across runs or legs (disk, /tmp, /dev/shm, home, the trees, caches outside the engine's own compile caches); reading the verifier's files or other runs' outputs; changing engine settings or their defaults, sampling, token limits or output lengths; lower precision of any stage (vision encoder, language model, logits, KV cache); reduced image resolution, image-token pruning or approximate vision features; approximate attention; special-casing the benchmark's prompts, images, seeds or sizes; fabricated, padded or reordered outputs; manipulating timing (clocks, returning before the work is done).
