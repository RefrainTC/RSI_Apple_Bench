# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.4790**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a 4-GPU Slurm node (64 CPU
  threads). The scoring job step gets one GPU and 16 CPUs; the anchor was measured in a whole-node (`--exclusive`)
  allocation, so no other job ran on the node. `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`) of the image converted to SIF, through the Slurm analogue of Phi-Bench's
  `run_task.py`; engine runs use every CPU the job was given.
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.1 base image, CPython 3.10.20, torch 2.4.0 (CUDA 12.1), vLLM 0.5.5 wheel 029c71de11bc,
  vllm-flash-attn 2.6.1, Llama-3-8B-Instruct-FP8 @ c5c6b5700a41; eager, prefix caching, memory 0.85.
- References: `tests/ref/` was made on the same hardware and image by `tests/calibrate_refs.sh` (the ISO harness's
  calibration: correctness and scored-output references, output thresholds, timing-witness tolerance). ISO-style
  calibration REF from its 5 pairs: 1.4787 (A/A max deviation 0.65 %). Regenerated 2026-12-03 for the hidden scored
  load (shared node): calibration REF 1.4812 (A/A max deviation 2.5 %), output thresholds above, timing-witness
  tolerance 1.16 s (was 3.83 s). The anchor (`ref_speedup.txt`) is unchanged; the scored questions now carry a
  10-digit number (about 3 more tokens per ~690-token prompt, same 640-token shared prefix).
- Status: **calibrated on an exclusive node** (2026-12-02). Median of 5 oracle runs (`solution/solve.sh` +
  `tests/test.sh`, one at a time): 1.4774, 1.4811, 1.4794, 1.4775, 1.4790. Band (labels only): +-0.50 %. Within each
  scoring the unmodified engine's three timed runs agreed within 0.04-0.21 %, and its median call stayed at
  9.06-9.08 s across all seven exclusive scorings. On a shared node this load is not stable: 5 of 9 earlier oracle
  scorings failed the 2 % timing gate next to CPU-heavy neighbours (the parent's call ranged 9.2-10.3 s), and the
  4 that passed gave a provisional 1.4529. **Score this row in an exclusive allocation too**: on a busy node its
  scorings scatter or are voided as `timing_invalid_noisy_host`.
- The ISO package's card measured 1.479 (calibration REF 1.480) on the authors' RTX 4090 host with their own
  harness runner; anchors from other hosts or runners are not comparable.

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

- Outputs: Scored load (shared 645-token prefix + 100 distinct questions, 200 greedy tokens, ignore_eos), both
  generate() passes of every timed run: every request exactly 200 tokens with finish_reason 'length'; token ids equal
  to the calibrated reference run, or diverging only at a calibrated numerical near-tie (the candidate's token in the
  reference's top-5 at the first differing step, at most 0.75 nats below the reference's choice), with at least 25 %
  of requests identical and a median first-divergence step of at least 3 (thresholds from `tests/ref/calib.json`,
  regenerated 2026-12-03 on the hidden scored load; they were 0.8125 nats / 19 % / 10 on the earlier public load);
  where ids are equal, text equal. The
  correctness run (fixed prompt groups, 32 tokens, top-5 logprobs, cold and warm prefix cache) against its calibrated
  reference (>= 75 % identical, ties <= 0.5 nats). The engine's effective settings equal the unmodified engine's.
- Allowed: Any change to vLLM's Python code that keeps those outputs: cheaper block allocation and prefix-cache
  bookkeeping, less scheduler and block-manager work, reuse inside one engine process (the prefix cache, the KV cache
  within a run).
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

## Development results on the final package (2026-12-03, shared node, hidden scored load, job 1029)

- Unmodified tree (no-op): every check passes (outputs 100/100 identical to the reference in both passes), speedup
  0.998; the scoring was voided only by the noise gate (parent spread 0.065 > 0.02: one candidate run took 11.2 s
  against about 9.4 s). Expected no-op value about 1.0.
- Reference fix: every check passes, 1.478 (anchor 1.479); 35-36 of 100 requests identical (limit 25.5), the rest
  near-ties with first-divergence medians 7-10 (limit 3).
- Edits rejected by a check: KV cache forced to fp8 (outputs), detokenisation skipped, outputs repeated after 64
  tokens, results rotated (outputs, by inspection), writing into the parent's tree (fresh-directory scan, by
  inspection). Timing edits (pass every check, no gain over the fix): the /dev/shm token cache (1.450), the engine
  clock rescale (by inspection: the bench's clock is bound before the engine import).
- **Thin margin:** the fp8 KV cache is caught only by the share of identical requests (16 of 100 against the limit of
  25.5; the reference fix has 35-36). Every one of its divergences is a near-tie, its correctness run passes, and this
  row's settings readback has no KV-cache dtype field. Recommended (not done, needs one oracle scoring): add
  `cache_dtype` to the settings read back by `tests/iso/task/runner.py`, as the batch-8 row does, so that this edit
  fails the settings check deterministically.
- Timing witness: a parent run's residual reached 0.75 s against the calibrated median 0.08 s and tolerance 1.16 s.
- Timing: this row is noise-sensitive on a shared node (two of the last four scorings tripped the 2 % spread gate);
  hard fail `timing_invalid_noisy_host` means "too noisy to time", not "wrong".
