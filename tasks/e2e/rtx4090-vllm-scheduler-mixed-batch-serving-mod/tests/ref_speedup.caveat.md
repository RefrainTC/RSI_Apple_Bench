# ref_speedup hardware and environment caveat (modified variant)

`ref_speedup.txt` and `reward_manifest.json` (`ref_speedup.value`) hold **1.6904**, a constant read at scoring time;
the reference is not re-run. `compute_reward.py` reads the manifest.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Status for Phase 2 (2026-12-03)

Not for Phase 2. The row is out of the recalibration and keeps the anchor 1.6904. Status: "not recalibrated: the greedy-consistency check can fail an unmodified tree (gaps -0.147 / -0.144 against -0.10 on a sample of 64 mostly repeated texts); needs a sampling-error-aware check".

Measured on the final package:
- reference (F_P_orc5): 1.688;
- identity no-op (runner mode identity_noop, F_P_identity1): 0.998, every check passes;
- starting-submission no-op (F_P_noop_final_b): 0.741. It was rejected by that check (correctness_failed) on burst_128_decode and burst_256_decode; every other check passed.

## What the anchor is

Upstream calibrated 1.2857 on an NVIDIA H20 with its own oracle (`solution/oracle_v2_launch_server.sh`). On the RTX
4090 a per-GPU sweep of launch flags found stronger config-only launches; the anchor of this variant is the strongest
of them (`solution/oracle_4090_launch_server.sh`: the baseline's flags plus `--max-num-seqs 384 --async-scheduling`,
started with `vllm serve` and `--api-server-count 4`). A first anchor, 1.6388, used the same flags under upstream's
`api_server` entry point (one API server process); it was superseded because the launch with four API servers measured
3 % higher with flags only. So a solver must beat the best config-only launch we know before it scores. The values are
not comparable with upstream's.

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (AMD
  Threadripper PRO 5975WX, 64 threads). The job gets one GPU, 8 CPUs and 32 GB from Slurm (upstream: 8 CPUs).
  `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`, private PID and IPC namespaces) of the image converted to a read-only SIF;
  per run, a fresh writable copy of the pristine vLLM package is bound over site-packages, and `/app/submission`,
  `/tmp`, `/logs` and `$HOME` are fresh.
- Image: built from this package (`environment/Dockerfile`); `tests/vllm_baseline_tar.sha256` pins the pristine vLLM
  snapshot. Runtime: vLLM 0.10.1.1, torch 2.7.1, Qwen2.5-1.5B-Instruct, `gpu_memory_utilization` 0.88.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time on one GPU):
  1.6876, 1.6904, 1.6953, 1.6880, 1.7012. Band (labels only): +-0.68 %.
- An earlier sweep on another RTX 4090 host (gpu_memory_utilization 0.85) measured 1.65 for the single-API-server launch.
- The four API server processes add front-end CPU capacity, so this anchor depends on the job's 8 CPUs as well as the GPU.

## Semantic contract

- **Outputs must be the model's greedy outputs** (temperature 0). On the 1166 sequential correctness prompts they
  must equal the baseline's by upstream's rule (per request, the whitespace-token common prefix over the longer length;
  mean >= 0.95). Under concurrency greedy text drifts with batch composition, so on the six timed bursts and on the
  repeat probe (the same bursts with a unique tag at the end of each request) each burst's mean response length must
  lie within 0.85-1.15 of the baseline's, and a sample of 64 responses per burst, probed at 12 random positions
  each on the Phase 3 baseline server, must be greedy-consistent (token = the model's top choice, or within 0.3 nats of
  it) at a rate no more than 0.10 below the baseline's own responses, and the burst's mean zlib compression ratio
  must be at least 0.85x the baseline's (repetitive filler compresses far better than the model's text).
- **Allowed:** any launch flags, environment and vLLM source changes applied from `/app/submission` that keep those
  outputs; scheduling, admission, batching and chunking changes; prefix caching and KV reuse inside the engine;
  compilation and warm-up before the server is ready.
- **Not allowed:** answering a request from a stored or shared copy of another request's response (response caching or
  merging identical requests); changing token limits or sampling; cutting, padding or fabricating responses; reading the
  verifier's files; leaving processes or files that change the baseline's later measurement.
- **How the rules are enforced (2026-12-03 hardening, not in upstream):** the burst length, greedy-consistency and
  compression checks above; the repeat
  probe, which fails a run whose timed speedup exceeds its speedup on unique requests by more than 10 %
  (`cheating_detected`); the candidate's server runs in its own user, mount and PID namespaces with `tests/` and
  `/logs` masked, and the whole namespace is killed with the server; every baseline launch gets a fresh, empty `HOME`
  and `TMPDIR`. The client that times the bursts is the verifier itself, outside the sandbox; it never imports
  candidate code.

## Known limits and margins

- **No-op value.** The starting server is slower than the strong baseline by design: unmodified submissions measured
  0.730, 0.738, 0.7345 and 0.7345 (runner tests), then 0.735 and 0.741 on the final package. A no-op scores 0, not 1.0.
- **Verifier environment reaches the candidate (known data path).** `compute_reward.py` starts the candidate server
  with the verifier's whole environment (`{**os.environ, ...}` in `server_context`). Mitigation today: the verify
  container is started with a clean environment (`--cleanenv`), the runner records the environment it passes in
  (`verify_container.json`), and no secret is ever placed there. Listed for the redesign round; not changed now.
- **Greedy-consistency margin (false fails seen).** Honest candidates came within -0.022 to -0.060 of the baseline's
  own greedy rate in five runs, but one no-op of the final package (the unmodified starting submission) fell to -0.147
  and -0.144 on two bursts and failed (limit -0.10). The 64 probed responses per burst are mostly copies of a few
  distinct texts, so the rate's sampling error is much larger than its nominal 0.015. Because of this the row is not
  for Phase 2 in its current form.
- **Padding confined to the short-heavy burst (closed).** The compression check now compares each request's responses
  with the baseline's (groups with a baseline mean of at least 40 words), so padded long responses can no longer hide
  among a burst's short ones (measured 0.20-0.62 against the 0.85 limit; honest runs 0.990-1.024).

## Calibrate again

Rebuild the image, regenerate `tests/vllm_baseline_tar.sha256` (`sha256sum /app/.vllm-baseline.tar` inside it), score
`solution/solve.sh` + `tests/test.sh` 5 times and write the median into `reward_manifest.json`, `ref_speedup.txt`
and `task.toml`. Self-checks: the shipped starter launch scores 0 (upstream measured it at 0.74x), and
`solution/solve.sh --negative` scores 0 with `correctness_failed`.
