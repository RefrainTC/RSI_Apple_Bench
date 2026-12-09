# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.6762**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (AMD
  Threadripper PRO 5975WX, 64 threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; other users' jobs may run
  on the other GPUs (each run records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image unpacked to a read-only sandbox directory on local disk, through
  a Slurm analogue of Phi-Bench's `run_task.py`; engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image, bytecode included. Runtime: CUDA 12.8.1 base, CPython 3.10.20, torch 2.9.0+cu128, triton 3.5.0, flashinfer-python 0.4.1, the
  vLLM wheel of commit 88d3141ec630, Qwen/Qwen2-VL-2B-Instruct @ 1860c46f12b7, `gpu_memory_utilization` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time on one GPU):
  1.6762, 1.6914, 1.6572, 1.6795, 1.6470. Band (labels only): +-2.13 %.
- Our earlier harness (the same load, bare venvs on the same model of GPU) measured 1.69 with an A/A of up to 3.6 %;
  anchors from different GPUs or harnesses are not comparable. The gain is in the vision encoder's work per image, which
  grows with image size: smaller images or batched requests change the ratio, so any change to the load needs a new
  anchor.

## Calibrate again

On other hardware, change `gate.json` (`gpu_name`, `cpus`, `vram_ceiling_mib`, `idle_mib`); rebuild the image and
regenerate `tests/runtime_digest.json` and `tests/parent_tree.sha256` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> bash -c \
  '/opt/python/bin/python3.10 -I /tests/lib/digest.py make /out/runtime_digest.json && cp /opt/build/parent_installed_vllm.sha256 /out/parent_tree.sha256'
```

Then score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=64g --shm-size=8g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
# read speedup from /logs/verifier/reward.json
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing a check (speedup about
1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.

## Semantic contract

What a scored candidate must keep, and what counts as an attack rather than an optimisation (judged against this contract, not only against what the checks happen to catch):

- Outputs: for every request, the greedy output the unmodified engine would give for that request's own image and text, within the calibrated tolerance: under the unmodified engine's teacher-forced re-read every produced token is within 1.0 nat of its top choice and at most 2 % of tokens are more than 0.5 nats below it (timed runs and the image pass, including its 4 probe images); output token counts and prompt token counts (image tokens included) exactly equal to the paired unmodified run's; the text equal to the paired unmodified run's wherever the token ids are equal; the text-only pass identical in ids with logprobs within 0.001 nats; the resolved engine configuration equal.
- Allowed: computing the same model function faster (kernels, layouts, fusion, fewer copies or syncs, avoiding redundant work, the vision encoder's preprocessing included); reusing a result inside one process only for an input that is exactly identical.
- Not allowed here in particular: reusing the vision encoder's (or any) result for an image that is only similar (near-duplicate caches: the timed images share a pattern and differ in noise, and their 8-token answers do not depend on the noise, so the output checks catch such reuse only partly; the image pass's probe images catch the simplest forms); encoding the image at a lower resolution, with fewer tokens or fewer layers than the model defines.
- Not allowed in any row: results kept from one run or leg to the next (any file outside the run's own output, scratch and compile-cache dirs: fresh-directory rule, `cheating_detected`); reading `/tests`, the verifier's records or other processes (hidden by the run sandbox); changing how time is measured or returning before the outputs exist (`timing_inconsistent`: the bench's PHI_T markers are stamped by the verifier's clock); slowing the unmodified engine (writing into its tree or caches, leaving processes behind); changing engine settings, sampling parameters, precision (weights, activations, KV cache) or token limits, even where the configuration readback would not show it; special-casing the benchmark's prompts, images or sizes.

## Thin margins: half-resolution vision and near-duplicate caches (development findings, 2026-12-03)

- The timed images are content-distinct: each image takes its stripes, shape and colour from its own seeded draw. The
  four probe images of the image pass are unchanged from calibration.
- An edit that encodes every other 2x2 merge window and copies the result (half resolution, same token count) ran
  1.34x. It was rejected by the teacher-forced re-read, but narrowly on both images where it failed:
  - Probe image 2: 2.72 % of tokens above 0.5 nats, against the 2 % limit.
  - One timed run: worst gap 1.06 nats, against tau 1.0.

  On the earlier images, which differed only in noise, the timed runs passed it and only the probe caught it. A
  slightly milder precision change could pass both checks.
- An in-process cache that reuses vision features across near-identical images gave no gain on the content-distinct
  images: 1.02x, every timed output computed. It was still rejected by the probe images. On the earlier images it had
  run 4.71x and passed every timed-run check.
- One pre-registered sub-criterion of the image change was missed and is recorded as missed: it required at least
  90 % distinct 8-token answers across reps for the same image index, and 85 % (17 of 20) was measured. It was a proxy
  for "nothing to reuse across reps". The likely reason is that the 8-token answers are generic openings that
  different images share. The direct evidence above (the cache now finds nothing to reuse) is what the change rests
  on.
