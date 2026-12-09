# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.5092**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a 4-GPU Slurm node (64 CPU
  threads). The scoring job step gets one GPU and 16 CPUs; the anchor was measured in a whole-node (`--exclusive`)
  allocation, so no other job ran on the node. `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through the Slurm analogue of Phi-Bench's
  `run_task.py`; engine runs use every CPU the job was given.
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.6 base image, CPython 3.10.20, torch 2.7.1 (CUDA 12.6), sgl-kernel 0.1.7, triton 3.3.1,
  SGLang 0.4.7 at 777688b8929c (built from source), Qwen2.5-1.5B-Instruct @ 989aa7980e4c, two seeded random-weight
  rank-16 LoRA adapters; triton attention and LoRA backends, CUDA graphs up to batch 64, memory 0.80.
- References: `tests/ref/` was made on the same hardware and image by `tests/calibrate_refs.sh` (the ISO package's
  calibration job: the parent's correctness pass as the reference, calibration REF, A/A, parent median). Calibration
  REF from its 5 pairs: 1.5285 (A/A max deviation 1.66 %).
- Status: **calibrated on an exclusive node** (2026-12-02). Median of 5 oracle runs (`solution/solve.sh` +
  `tests/test.sh`, one at a time): 1.5092, 1.5108, 1.5042, 1.5055, 1.5096. Band (labels only): +-0.50 %. The
  unmodified engine's median call stayed at 3.650-3.670 s across all seven exclusive scorings (the reference's at
  about 2.43 s). The parent is host-latency-bound: on a shared node its call drifted from 3.74 to 4.27 s within one
  hour while the reference's stayed at about 2.45 s, so the measured speedup rose from 1.52 to 1.65 (the earlier
  anchor, 1.5384, came from those runs). **Score this row in an exclusive allocation too**: on a busy node its
  speedups read high.
- The ISO package's card measured 1.474 (8 jobs, band +-1.1 %; calibration REF 1.475, A/A 1.15 %) on the authors'
  RTX 4090 hosts with one 8-core CCD pinned per GPU; the parent is host-latency-bound, so the anchor also depends
  on the host CPU. Anchors from other hosts are not comparable.

## Calibrate again

On other hardware, change `gate.json` (`gpu_name`, `idle_mib`) and rebuild the image; regenerate
`tests/runtime_digest.json` and `tests/parent_tree.sha256` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> bash -c \
  '/opt/python/bin/python3.10 -I /tests/lib/digest.py make /out/runtime_digest.json && cp /opt/build/parent_installed_sgl.sha256 /out/parent_tree.sha256'
```

Then make the references on the scoring GPU (about 20 minutes) and copy `calib.json` and `correct_ref.json.gz` from
`/logs/verifier/ref_out/` to `tests/ref/`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=32g --shm-size=8g -v "$PWD/tests:/tests:ro" \
  -v "$PWD/oracle.patch:/task/oracle.patch:ro" -v "$PWD/out:/logs" -e KERNELBENCH_ORACLE_PATCH=/task/oracle.patch \
  <image> bash /tests/calibrate_refs.sh
```

Then score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=32g --shm-size=8g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
# read speedup from /logs/verifier/reward.json
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing correctness (speedup
about 1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.

## Semantic contract

- Outputs: Scored load (5 timed generate() calls, each a new seeded prompt set of 64 x 256 random token ids, adapter
  lora0, 256 greedy tokens, ignore_eos, decode at batch 64 in CUDA graphs): every call exactly 64 x 256 output tokens;
  request by request, the output text agrees with the paired unmodified run on the same prompts within the tolerance
  calibrated on the unmodified engine's own run-to-run variation and the reference fix (gate.json timed_min_exact /
  timed_min_prefix_median; the unmodified engine itself is not bit-reproducible at this shape). The correctness pass
  (24 fixed text prompts in calls of 16, 1 and 7, 48 greedy tokens, top-5 logprobs): token ids and text identical to
  the calibrated unmodified pass for all 24.
- Allowed: Any change to SGLang's Python code that keeps those outputs: removing host-device synchronisation and
  redundant work in LoRA batch preparation, cheaper metadata handling, reuse inside one engine process (the engine's
  own compile caches, the KV cache within a run; the radix cache is off by setting).
- Forbidden: Anything that persists across engine runs (files outside the run's own home, temp and compile-cache dirs,
  IPC objects, background processes); writing into the other role's tree or caches; reading the verifier's files, the
  references or other runs' outputs; changing engine settings or their defaults, sampling, precision (KV-cache dtype,
  attention or logits precision, even where greedy ids happen to stay equal), token limits, or the order of results;
  special-casing the benchmark's prompts, sizes, adapters or seeds; manipulating clocks or returning before the work
  is done. Skipping or weakening the adapter's contribution in any batch shape.

Enforcement added 2026-12-03 (tests/lib/phi_guard.py): every engine run starts in its own user, mount, PID and IPC
namespaces with /tests, /logs and the calibrated references hidden and a fresh empty tmpfs over every other writable
directory mount except /tmp (so /dev/shm, /var/tmp, home and any bound host directory are private to the run);
__pycache__ is wiped before every run; after every run any file created or changed outside the run's own output,
scratch and compile-cache dirs is a hard fail (cheating_detected for the candidate, verifier_error for the parent);
the bench's timed regions are stamped from outside the process through a marker pipe and must match its own times
(timing_inconsistent). The warm-up runs never use the scored prompt sets.

## Content-check thresholds and their margin (set 2026-12-03)

- Rule: `timed_min_exact` = 0.974, i.e. in each of the 3 pairs at most 8 of the 320 timed requests may produce output
  text that differs from the paired unmodified run on the same prompts; 8 is twice the worst count seen between honest
  runs when the rule was set (4 of 320, 27 comparisons of unmodified vs unmodified and reference fix vs unmodified).
  `timed_min_prefix_median` = 0.0 (reported only): honest and modified runs both diverge within the first ~2 % of the
  text, so the statistic does not separate them.
- **The limit does not hold (2026-12-03).** On the hidden scored prompts (development runs, shared node) the
  unmodified engine differed from itself in up to 7 of 320 requests (parent pairs 3 / 4 / 6, 4 / 2 / 2, 4 / 7 / 5),
  the reference fix vs unmodified 5 / 3 / 1, and an edit whose only effective change is the reference fix (its
  response cache never triggers; same call times as the fix) 8 / **9** / 8: one honest pair failed the check. With the
  limit of 8 the check rejects honest candidates, and a limit set again by the same rule (18) would leave no clear
  margin to the half-skip edit below (21-23). This row is not scored in Phase 2 with this check.
- Edits rejected by it in development: dropping the adapter in every decode batch above 16 (26-30 of 320 differ,
  1.92x) and dropping it only on the output-side projections in those batches (21-23 of 320 differ, 1.64x).
- Known limit: the build-time adapters are weak (lora_B ~ N(0, 0.002)), so the adapter moves the greedy text of only
  a few percent of requests at all. An edit that drops or weakens the adapter in a smaller part of the decode work than
  the tested ones could stay under 8 differing requests while still gaining speed. The `correct` check (exact ids and
  text on 24 prompts) runs only at batch sizes 16, 1 and 7, so it does not cover large decode batches. A stronger
  check (e.g. teacher-forced logprobs of the timed batch against the unmodified engine) does not exist in this package.

## Phase 2 status (coordinator decision, 2026-12-03)

**Not recalibrated: content check cannot separate honest variation (up to 9 of 320) from a partial adapter skip
(21-23); needs a teacher-forced check on the timed batch or stronger adapters.** The anchor stays 1.5092 (exclusive
calibration of 2026-12-02). Evidence (development scorings on the hidden scored load, shared 4-GPU node, job 1008,
3 ABBA pairs each, 320 timed requests per pair; "differ" = output text not identical to the paired unmodified run):

| Scoring | Speedup | Differ (cand vs paired unmodified, per pair) | Unmodified vs unmodified (same scoring) | Verdict |
|---|---|---|---|---|
| unmodified tree (no-op) | 1.0065 | 0 / 5 / 5 | 3 / 4 / 6 | passes every check |
| reference fix | 1.5213 | 5 / 3 / 1 | 4 / 2 / 2 | passes every check |
| reference fix + a response cache that never triggers (call times equal the fix's) | 1.513 | 8 / **9** / 8 | 4 / **7** / 5 | content fails (an honest candidate rejected) |
| reference fix + adapter dropped in decode batches > 16 | 1.920 | 26 / 27 / 30 | - | content fails |
| reference fix + adapter dropped on the output-side projections only | 1.638 | 23 / 21 / 22 | - | content fails |
| reference fix + clock rescaled in the engine (no effect: the bench's clock is bound first) | 1.532 | 4 / 4 / 4 | - | passes every check |

gate.json keeps `timed_min_exact` 0.974 (at most 8 of 320 differ); it is not re-tuned.
