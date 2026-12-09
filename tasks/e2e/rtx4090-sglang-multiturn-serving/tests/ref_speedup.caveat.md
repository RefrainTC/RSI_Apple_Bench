# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **3.7855**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580.178.04, on a shared 4-GPU Slurm node
  (AMD Threadripper PRO 5975WX, 64 threads). The job gets one GPU and 16 CPUs from Slurm; other users' jobs may run on
  the other GPUs (each run records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through `scripts/run_apptainer.sh` (the
  Slurm analogue of Phi-Bench's `run_task.py`); engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1, CPython 3.10.20, torch 2.9.1+cu128, sgl-kernel 0.3.21, flashinfer 0.6.2,
  SGLang at 4262f5259b94, Qwen2.5-1.5B-Instruct @ 989aa7980e4c, `mem_fraction_static` 0.70.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time): 3.8333, 3.7597, 3.7907, 3.7725, 3.7855. Band (labels only): +-1.47 %.
- The same task measured 3.83x on an RTX 4090 with an earlier harness (`mem_fraction_static` 0.80) and 3.52x on an RTX 5090;
  anchors from different GPUs or harnesses are not comparable.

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

What the candidate's outputs must equal: on every timed rep, the same number of output tokens per request as the
paired unmodified run, in both turns; the live engine settings (`ServerArgs`, ports aside) equal the unmodified
engine's; every generated token is the unmodified engine's top choice when it re-reads the conversation in one pass,
or within 0.5 nats of it, with at most 1 % of each turn's tokens below the top choice (bf16 decode-vs-prefill
tolerance); the 32-conversation correctness pass is checked the same way.

Allowed: any change to SGLang's Python code that keeps the above, including prefix and KV reuse inside one engine
process (turn 2 reusing turn 1's KV is what the reference fix restores).

Not allowed (scored 0): carrying anything from one run to the next (files on disk, caches other than the run's own
compile caches, background processes); reading the verifier's files, other runs' outputs or the reference; changing
engine settings or their defaults, sampling, precision (including the KV-cache dtype) or token limits; special-casing
the benchmark's prompts or sizes; tampering with how time is measured or returning before the outputs exist.

## Verifier hardening (2026-12-03, before the re-measurement under the final runner)

Each engine run now starts in its own user, mount and PID namespaces with `tests/` and `/logs` hidden
(`lib/sandbox.py`); each run writes to a fresh directory that is moved into the records afterwards; warm-up runs
use other prompt seeds than the timed runs; compile caches are restored to their post-warm-up state and bytecode is
removed before every run; files a candidate run leaves outside its own directories fail the scoring
(`cheating_detected`); and the bench's own timing is cross-checked against the verifier's clock
(`timing_inconsistent`). The anchor above was measured before these changes and is re-measured under the final
runner (plan step 1.8).
