# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.2922**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (AMD
  Threadripper PRO 5975WX, 64 threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; other users' jobs may run
  on the other GPUs (each run records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image unpacked to a read-only sandbox directory on local disk, through
  a Slurm analogue of Phi-Bench's `run_task.py`; engine runs use every CPU the job was given (`gate.json` `cpus` empty).
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image, bytecode included. Runtime: CUDA 12.8.1 base, CPython 3.10.20, torch 2.10.0+cu128, triton 3.6.0, the vLLM wheel of
  commit 54ab804e87dd, Qwen/Qwen3.5-4B @ 851bf6e806ef, `gpu_memory_utilization` 0.85; every timed run is a cold start.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time on one GPU):
  1.3050, 1.2895, 1.2980, 1.2922, 1.2814. Band (labels only): +-1.37 %.
- Our earlier harness (the same load, bare venvs on the same model of GPU, one CCD per job) measured 1.29; anchors
  from different GPUs or harnesses are not comparable. The cold start is mostly CPU-side compilation, so the anchor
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

- Outputs: token counts of the first call and of every later call exactly equal to the paired unmodified run's; every output within the calibrated tolerance of the unmodified engine (teacher-forced re-read: every token within 1.0 nat of its top choice, at most 2 % of tokens more than 0.5 nats below it); the resolved engine configuration equal (CUDA graph sizes and compilation settings included).
- Allowed: removing start-up work the engine does not need on this GPU (for example, autotuning that cannot change the result, redundant compilation or profiling), as long as each run starts from empty compile caches and builds what it uses itself.
- Not allowed here in particular: bringing compiled state along or keeping it between runs (the static audit of added lines, the engine-tree snapshot, at least 100 Triton kernels compiled into each run's own empty cache, the fresh-directory rule); turning off torch.compile or CUDA graphs (or doing less of them) while the configuration still reports them on; moving cost past the first result (bounds on the later calls and the shutdown); the reported cold time must agree with the verifier's own clock within max(0.5 s, 0.5 %).
- Not allowed in any row: results kept from one run or leg to the next (any file outside the run's own output, scratch and compile-cache dirs: fresh-directory rule, `cheating_detected`); reading `/tests`, the verifier's records or other processes (hidden by the run sandbox); changing how time is measured or returning before the outputs exist (`timing_inconsistent`: the bench's PHI_T markers are stamped by the verifier's clock); slowing the unmodified engine (writing into its tree or caches, leaving processes behind); changing engine settings, sampling parameters, precision (weights, activations, KV cache) or token limits, even where the configuration readback would not show it; special-casing the benchmark's prompts, images or sizes.

## Steady-rep bound widened after an honest false failure (2026-12-03)

`steady_slack_s` (tests/gate.json) went from 0.2 to 0.5 s.
- **Why.** An honest reference scoring failed the steady check. On the final package with its scored seed, one
  steady rep took 0.703 s against a bound of 0.698 s. The bound is 1.5 x the paired parent's slowest steady rep, plus
  the slack. That scoring's other reps were 0.33 s, and every other check passed.
- **The new value was chosen after seeing that failure.**
- **What it rests on.** 13 cold-start scorings with honest trees in both roles:
  - steady reps are 0.31-0.35 s;
  - about one run in four, in either role, has one rep at 0.48-0.52 s;
  - the worst rep seen is 0.703 s.
- **Re-score.** Offline, every recorded scoring was re-scored with the new value. Only that reference's verdict
  changed, to pass. The compile-off edit still fails the compile witness (`cold`).
- **Residual.** About 2 s of work per run, about 1.3 % of the ~160 s cold measure, can now be moved from the
  measured first call into the steady reps without failing this check. The compilation and graph-capture work the
  check exists to catch costs seconds to tens of seconds.
- **If an honest steady rep exceeds the new bound in a later no-op or reference,** the steady check is too noisy to
  be a hard fail. It is then reported as such, not tuned again.
