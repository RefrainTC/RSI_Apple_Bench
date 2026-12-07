# Modifications against the upstream task (Apache-2.0, section 4(b))

This package is a **modified variant** of Phi-Bench's `tasks/e2e/vllm-scheduler-mixed-batch-serving/task` at commit
`90d7251b03f51ebf30a3ffdf0323aed764fd920e` (https://github.com/one2piece2hello/faibench_LLM_Infra_Bench), licensed
under the Apache License 2.0 (`LICENSE`, `NOTICE`). It is calibrated for one NVIDIA GeForce RTX 4090. Its scores are
not comparable with upstream's H20 row.

| File | Change |
|---|---|
| `tests/launch_baseline.sh` | before every baseline launch (Phase 1 and the Phase 3 re-check), check the sha256 of the pristine vLLM snapshot and re-install it into site-packages; `PYTHONNOUSERSITE=1`. Upstream re-installed it once, before Phase 1, so Phase 3 measured the baseline on whatever the candidate had patched. Launch flags unchanged. |
| `tests/test.sh` | the GPU must be an RTX 4090 (`hardware_mismatch`); the snapshot's sha256 must equal `tests/vllm_baseline_tar.sha256` (`cheating_detected`); `SCORE_PORT_BASE` moves the two server ports and vLLM's internal ports for a shared host network. |
| `tests/compute_reward.py` | the two server ports are read from `PHI_BASELINE_PORT` / `PHI_CANDIDATE_PORT` (defaults 30000 / 30001 as upstream). |
| `tests/reward_manifest.json` | `variant_of` block; `ref_speedup` re-measured on the RTX 4090 with a different reference (the strongest config-only launch measured on that GPU, `solution/oracle_4090_launch_server.sh`: a per-GPU flag sweep's best, started with `vllm serve` and 4 API servers); upstream's H20 value kept under `ref_speedup.upstream_h20`; stale "0.5 at REF" prose corrected to the code (0 at REF). |
| `tests/vllm_baseline_tar.sha256`, `tests/ref_speedup.txt`, `tests/ref_speedup.caveat.md` | added. |
| `tests/tools/generate_prompts.py` | moved from `scripts/` (it regenerates the hidden correctness prompts; it never entered the image). |
| `environment/Dockerfile` | `TORCH_CUDA_ARCH_LIST` default 8.9; the added dev benchmark copied in; header. Runtime recipe unchanged. |
| `environment/dev/` | added: a concurrent-burst dev benchmark (`/app/dev_bench.sh`) on public filler prompts. |
| `instruction.md` | hardware words (H20 -> RTX 4090); the loop16 paragraph replaced by the single-submission rule; one sentence saying this is a modified variant; the dev benchmark listed; the closing section in English. |
| `task.toml` | rewritten for this row (id, hardware, single submission, anchor). |
| `solution/solve.sh` | ours (lands `oracle.patch` / `negative.patch`); upstream's kept as `solution/solve_upstream.sh`. |
| `solution/oracle_4090_launch_server.sh`, `solution/negative_4090_launch_server.sh`, `oracle.patch`, `negative.patch` | added. |
| `environment/loop_overlay/` | removed (single-shot image only). |
| `tests/compute_reward.py` (2026-12-03 hardening) | (1) the responses of the timed bursts are kept (outside the makespan clock); per burst their mean length must lie within 0.85-1.15 of the baseline's, and a sample of 64 per burst is probed at 12 random positions on the Phase 3 baseline server after its timed bursts, where the share of greedy-consistent tokens must not fall more than 0.10 below the baseline's own responses (`correctness_failed`), and their mean zlib compression ratio must be at least 0.85x the baseline's (repetitive filler compresses far better; added the same day after a length-matched padding edit was described) (`correctness_failed`); upstream's prefix match is reported as a diagnostic (greedy text drifts with batch composition). (2) A repeat probe: after its timed bursts each server runs the same bursts once more (2 rounds, untimed for the score) with a unique random tag appended to every request; the timed speedup may exceed the probe's speedup by at most 10 % (`cheating_detected`). (3) The candidate's launch script runs in fresh user, mount and PID namespaces (`unshare`) with `tests/` and `/logs` masked; the namespace dies with the server; a self-test fails the run as a harness error if the host does not allow it. What is timed is unchanged. |
| `tests/launch_baseline.sh` (2026-12-03 hardening) | every baseline launch gets a fresh, empty `HOME` and `TMPDIR`, so nothing a candidate wrote there reaches the Phase 3 baseline. Launch flags unchanged. |
| `instruction.md` (2026-12-03 hardening) | one paragraph: burst responses are checked, response caching / request merging scores 0, the server runs in its own process namespace. |
| `instruction.md` (2026-12-03, runner) | `/app/repo` described as a read-only copy of the unmodified vLLM source (it is under the runner, and changes there were never used: the verifier restores site-packages and scores `/app/submission`); vLLM changes are kept under `/app/submission` and applied by `launch_server.sh`, as the starting script already said. |
| `adversarial/`, `provenance.json` | added (never in the image). |

Unchanged: `tests/prompts.jsonl`, the timed bursts, the sequential latency gate, the token-match gate, the decode
probe, the B-A-B order, every threshold, the reward code, `submission/launch_server.sh`, `scripts/run_dev_bench.py`,
`pre_artifacts.sh`, `environment/entrypoint.sh`, `environment/timer.sh`, `environment/frontier-task-init.sh`.
Known upstream behaviour kept on purpose: vLLM has no `/flush_cache` endpoint (the POST returns 404 and is ignored),
so the prefix cache is not flushed between rounds and the long-prefill bursts are mostly prefix-cache hits.
