# tests/: the verifier

The ISO package for this task ships a benchmark, a run plan and an analysis, but no agent-facing harness (no gate,
audit hook or timing witness). The verifier runs that benchmark and run plan inside this task's container and adds
the ISO harness's content gate from another ISO package. Files and where they come from:

| Path | Origin |
|---|---|
| `b3/sgl_b3.py` | the ISO package's benchmark (`b3/bench/sgl_b3.py`), unchanged |
| `b3/run.sh` | new, one line: runs `sgl_b3.py` in the role's venv (the role of the package's `run_b3.sh`) |
| `iso/harness/` | the ISO harness's content gate (kernel_gate.py with its client_stdlib_py310.json, lock_check.py, p2_gate_rules.py) from the ISO vLLM packages, unchanged except one line of `p2_gate_rules.py` (below) |
| `lib/candidate.py`, `lib/digest.py`, `lib/mkfarm.sh`, `compute_reward.py`, `test.sh` | the Φ pilot package's, adapted to the SGLang tree (paths, digested trees: venv, interpreter, model, LoRA adapters, timer) |
| `lib/score_b3.py` | new: the run plan of the package's `b3_cal.sh` (score: 2 warm-ups, the candidate's correctness pass, 3 ABBA pairs; refcal: its calibration) with `b3_job.sh` semantics (idle check, clean environment, 100 ms GPU sampling, memory watchdog at 92 %, 1200 s timeout, per-role compile caches, job_meta.json) |
| `lib/check_b3.py` | new: the package's `cal_analyze.py` analysis (pair speedups, output token counts, correctness pass against the calibrated parent pass) mapped to Φ hard fails |
| `lib/iso_gate.sh` | new: the ISO `snapshot_gate.sh` checks (kernel gate, locked files, rules on the diff) on the parent and candidate trees |
| `calibrate_refs.sh` | new: the package's calibration job (`b3_cal.sh cal` + `cal_analyze.py`) in this container; makes `ref/` |
| `ref/` | made on the RTX 4090 by `calibrate_refs.sh`: calib.json (calibration REF, A/A, parent median) and the parent's correctness pass |
| `gate.json` | the package's workload settings (`b3/env/6994_cal.env`, `6994_cor.env`) and this verifier's thresholds |
| `runtime_digest.json`, `parent_tree.sha256`, `ref_speedup.txt`, `ref_speedup.caveat.md` | made from the built image and the oracle runs |

The one change to the ISO code: `p2_gate_rules.py`'s `protected_reference` rule named the original authors' home
directory and user name; both alternatives were removed (`/home/` stays), as in the public ISO package.

Not carried over: the package's staging scripts and CPU pinning table (the container and Slurm's cgroup replace them),
its transfer loads (batch 16, batch 128, two adapters; reported on the card, not scored).

## Changes of 2026-12-03 (hardening before Phase 2)

- `lib/phi_guard.py` (new, the same file in every package of this batch): run sandbox, fresh-directory scan, marker
  pipe reader and the outer timing check.
- `lib/score_b3.py`: every run inside the sandbox, writing to a fresh `<work>/cur/<tag>` that is moved to `runs/<tag>`
  afterwards; `__pycache__` wiped before every run; fresh-directory scan after every run (`fd_hits`); marker pipe
  (`PHI_T_FD`); the two warm-up runs use `gate.json` `warmup_load` (prompt sets 5001-5005, not the scored 1-5).
- `b3/sgl_b3.py`: `SEED_BASE` (its default is the scored load's base; since 2026-12-03 a hidden 31-bit value instead of 0), `PHI_T` markers through an `os.write` and
  a `perf_counter` bound before SGLang is imported, and `texts.json` (every timed request's output text, written
  after the timed calls). Nothing inside the timed region changed.
- `lib/check_b3.py`: new `content` check (per-request output text of the timed calls vs the paired parent), the
  fresh-directory rule and the timing cross-check; `compute_reward.py` maps them to `cheating_detected`,
  `timing_inconsistent` and `verifier_error`.
