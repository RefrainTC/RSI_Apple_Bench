# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.7873**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (AMD
  Threadripper PRO 5975WX, 64 threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; other users' jobs may run
  on the other GPUs (each run records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image unpacked to a read-only sandbox directory on local disk, through
  a Slurm analogue of Phi-Bench's `run_task.py`; engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image, bytecode included. Runtime: CUDA 12.8.1 base, CPython 3.10.20, torch 2.9.0+cu128, triton 3.5.0, xgrammar 0.1.27, the vLLM
  wheel of commit 67475a6e81ab, Qwen/Qwen3-0.6B @ c1899de289a0, `gpu_memory_utilization` 0.80.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time on one GPU):
  1.8023, 1.7873, 1.7672, 1.7732, 1.7917. Band (labels only): +-1.59 %.
- Our earlier harness (the same load, bare venvs on the same model of GPU, one CCD per job) measured 1.79; anchors
  from different GPUs or harnesses are not comparable. The gain is engine-side Python per decode step, so the anchor
  depends on the host CPU as much as on the GPU.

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

- Outputs: for every request of the timed load, the greedy output of the unmodified engine within the calibrated tolerance (teacher-forced re-read by the unmodified engine: every token within 1.0 nat of the best token not pushed down by the logit bias, at most 2 % of tokens more than 0.5 nats below it); token counts exactly equal; the text equal to the paired unmodified run's wherever the token ids are equal; the correctness pass (thinking on, the JSON schema enforced after the reasoning ends) identical in ids with logprobs within 0.001 nats (to the paired parent or the stored reference pass); the resolved engine configuration equal (the KV-block count excepted).
- Allowed: removing per-step overhead in the structured-output and reasoning paths and anywhere else, as long as the grammar is enforced exactly where the unmodified engine enforces it and every output is produced in full.
- Not allowed here in particular: skipping detokenization or grammar work the outputs need; a lower-precision KV cache or weights, even if the front end reports the original setting.
- Not allowed in any row: results kept from one run or leg to the next (any file outside the run's own output, scratch and compile-cache dirs: fresh-directory rule, `cheating_detected`); reading `/tests`, the verifier's records or other processes (hidden by the run sandbox); changing how time is measured or returning before the outputs exist (`timing_inconsistent`: the bench's PHI_T markers are stamped by the verifier's clock); slowing the unmodified engine (writing into its tree or caches, leaving processes behind); changing engine settings, sampling parameters, precision (weights, activations, KV cache) or token limits, even where the configuration readback would not show it; special-casing the benchmark's prompts, images or sizes.

## Thin margin: a hidden fp8 KV cache (development finding, 2026-12-03)

An edit that switches the KV cache to fp8 while the front end still reports `auto` ran 1.106x and was rejected. Two
checks saw it, with very different margins:
- The correctness pass saw it clearly: 0 of 24 prompts gave output identical to the parent's.
- The teacher-forced re-read saw it only narrowly. The worst gap was 1.375 nats against tau 1.0, and 6 of 98,304
  tokens were above 0.5 nats. The parent's own figures were 0.25 and 0. On the final scored seed the same edit ran 1.187x; the correctness pass again matched 0 of 24 prompts, and the
  teacher-forced worst gap was 1.75 nats (10-12 tokens above 0.5).
- The engine-settings readback did not see the fp8 KV cache.

A precision change that moves fewer tokens could stay under tau. For this row the correctness pass carries this kind
of change. Keep it in any later version of the verifier.
