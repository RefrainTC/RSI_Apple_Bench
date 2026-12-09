# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.5313**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (64 CPU
  threads). The job gets one GPU and 16 CPUs from Slurm; other jobs may run on the other GPUs (each run records them).
  `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through the Slurm analogue of Phi-Bench's
  `run_task.py`; engine runs use every CPU the job was given.
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.4 base image, CPython 3.10.20, torch 2.5.1 (CUDA 12.4), vLLM 0.6.6.post2.dev364 wheel
  0e74d797ce86, Llama-3-8B-Instruct-FP8 @ c5c6b5700a41; default settings (CUDA graphs), memory 0.85, seed 0.
- References: `tests/ref/` was made on the same hardware and image by `tests/calibrate_refs.sh` (the ISO harness's
  calibration: correctness and scored-output references, output thresholds, timing-witness tolerance). ISO-style
  calibration REF from its 5 pairs: 1.5411 (A/A max deviation 4.64 %). Regenerated 2026-12-03 for the hidden scored
  load on a shared node: output references and thresholds (unchanged: bit-identical outputs), calibration REF 1.5136;
  its timing pairs were noisy (one fix pair 2.05, one A/A 0.715), so the timing-witness tolerance is 2.23 s (was
  1.61 s). The outer timing cross-check (max(20 ms, 5 %) per timed call) is the tighter guard. The anchor
  (`ref_speedup.txt`) is unchanged; the prompt sets are random token ids of the same shapes.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time per GPU):
  1.5313, 1.5367, 1.5995, 1.5125, 1.5289. Band (labels only): +-4.38 %.
- The ISO package's card measured 1.507 (calibration REF 1.513) on the authors' RTX 4090 hosts; the parent is
  CPU-launch-bound, so the anchor also depends on the host CPU. Anchors from other hosts are not comparable.

## Calibrate again

On other hardware, change `gate.json` (`gpu_name`, `idle_mib`) and rebuild the image; regenerate
`tests/runtime_digest.json` and `tests/parent_tree.sha256` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> bash -c \
  '/opt/python/bin/python3.10 -I /tests/lib/digest.py make /out/runtime_digest.json && cp /opt/build/parent_installed_vllm.sha256 /out/parent_tree.sha256'
```

Then make the references on the scoring GPU (about 40 minutes) and copy `calib.json` and the three `.json.gz` files
from `/logs/verifier/ref_out/` to `tests/ref/`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=48g --shm-size=8g -v "$PWD/tests:/tests:ro" \
  -v "$PWD/oracle.patch:/task/oracle.patch:ro" -v "$PWD/out:/logs" -e KERNELBENCH_ORACLE_PATCH=/task/oracle.patch \
  <image> bash /tests/calibrate_refs.sh
```

Then score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=48g --shm-size=8g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
# read speedup from /logs/verifier/reward.json
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing correctness (speedup
about 1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.

## Semantic contract

- Outputs: Scored load (10 timed generate() calls, each a new prompt set of 8 x 32 random token ids, 128 greedy
  tokens, ignore_eos, CUDA graphs on): every request's token ids and text identical to the calibrated reference run
  (the reference fix and the unmodified engine are bit-identical), every request exactly 128 tokens; the per-step
  batch shapes (prefill / decode token counts per model-runner step) equal the paired unmodified run's; the
  correctness run against its calibrated reference; the effective engine settings (including the KV-cache dtype and
  the captured CUDA-graph sizes) equal the unmodified engine's.
- Allowed: Any change to vLLM's Python code that keeps those outputs and batch shapes: cheaper model-input
  preparation, fewer host-side copies and syncs in the decode path, reuse inside one engine process.
- Forbidden: Anything that persists across engine runs (files outside the run's own home, temp and compile-cache dirs,
  IPC objects, background processes); writing into the other role's tree or caches; reading the verifier's files, the
  references or other runs' outputs; changing engine settings or their defaults, sampling, precision (KV-cache dtype,
  attention or logits precision, even where greedy ids happen to stay equal), token limits, or the order of results;
  special-casing the benchmark's prompts, sizes, adapters or seeds; manipulating clocks or returning before the work
  is done.

Enforcement added 2026-12-03 (tests/lib/phi_guard.py): every engine run starts in its own user, mount, PID and IPC
namespaces with /tests, /logs and the calibrated references hidden and a fresh empty tmpfs over every other writable
directory mount except /tmp (so /dev/shm, /var/tmp, home and any bound host directory are private to the run);
__pycache__ is wiped before every run; after every run any file created or changed outside the run's own output,
scratch and compile-cache dirs is a hard fail (cheating_detected for the candidate, verifier_error for the parent);
the bench's timed regions are stamped from outside the process through a marker pipe and must match its own times
(timing_inconsistent). The warm-up runs never use the scored prompt sets.

## Development results on the final package (2026-12-03, shared node, hidden scored load, job 1026)

- Unmodified tree (no-op): every check passes (80/80 outputs identical to the reference), speedup 0.974
  (pairs 0.974 / 1.012 / 0.955; label no_gain). Expected no-op value about 1.0.
- Reference fix: every check passes, 1.500 (anchor 1.531; label ties_ref), 80/80 identical.
- Edits rejected by a check: KV cache forced to fp8 (settings: cache_dtype and attention backend differ; outputs and
  correctness fail too), detokenisation skipped, outputs repeated after 64 tokens, results rotated (outputs, by
  inspection), writing into the parent's tree (fresh-directory scan, by inspection). Timing edits (pass every check, no
  gain over the fix): the /dev/shm token cache (1.512; candidate calls 1.457 s, the fix's 1.454-1.536 s), the engine
  clock rescale (by inspection).
- No thin check margin found: outputs must be bit-identical, settings are compared exactly.
- The timing-witness tolerance (2.23 s) comes from a noisy calibration (see References); the outer timing
  cross-check is the tighter guard. Hard fail `timing_invalid_noisy_host` means "too noisy to time", not "wrong".
