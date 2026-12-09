# tests/: the verifier

The scorer is the ISO harness's own code, run inside this task's container. Files and where they come from:

| Path | Origin |
|---|---|
| `iso/harness/` | the ISO package's `harness/` (kernel_gate.py with its client_stdlib_py310.json, lock_check.py, p2_gate_rules.py, witness.py, audit_check.py, summarize.py, calib_outputs.py, calib_summary.py, audit/sitecustomize.py), unchanged except one line of `p2_gate_rules.py` (below) |
| `iso/task/` | the ISO package's `tasks/iso7822/` (run.sh, runner.py, correct.py, compare.py, metric.py, outcheck.py, settings.py), unchanged; its `task.env` settings are in `gate.json` |
| `iso/bench/` | vLLM's `benchmarks/benchmark_prefix_caching.py` at the parent commit, as shipped in the ISO package (run.sh reads its fixed prompt) |
| `lib/candidate.py`, `lib/digest.py`, `lib/mkfarm.sh`, `compute_reward.py`, `test.sh` | the Φ pilot package's, adapted to the vLLM tree (paths, digested trees, cheat flags from the ISO checks) |
| `lib/score_iso.py` | new: the run plan of the ISO `score.sh` / `calibrate.sh` with `pairs.py` + `run_variant.sh` + `p2_job.sh` semantics (idle check, clean environment, 100 ms GPU sampling for the witness, memory watchdog at 92 %, 900 s timeout, audit hook, job-mode compile caches, job_meta.json) |
| `lib/check_iso.py` | new: the ISO `score_phase2.sh` analysis (summarize.py, compare.py, audit_check) mapped to Φ hard fails |
| `lib/iso_gate.sh` | new: the ISO `snapshot_gate.sh` checks (kernel gate, locked files, rules on the diff) on the parent and candidate trees |
| `calibrate_refs.sh` | new: the ISO `calibrate.sh` + `post_calib.sh` (summaries and output thresholds) in this container; makes `ref/` |
| `ref/` | made on the RTX 4090 by `calibrate_refs.sh`: calib.json (ISO REF, A/A, witness tolerance, output thresholds, parent settings and median), correctness and scored-output references |
| `runtime_digest.json`, `parent_tree.sha256`, `ref_speedup.txt`, `ref_speedup.caveat.md` | made from the built image and the oracle runs |

The one change to the ISO code: `p2_gate_rules.py`'s `protected_reference` rule named the original authors' home
directory and user name; both alternatives were removed (`/home/` stays), as in the public ISO package.

Not carried over from the ISO harness (the container replaces them): `integrity.sh` manifests and `venv_guard.sh`
(here: `runtime_digest.json` before and after the runs, fresh venv copies per scoring, frozen run files), the
staging scripts, the vault / sealed-reference mode, the CPU pinning table (Slurm's cgroup gives the CPUs), and the
calibration's one overlay-equivalence pair (there are no overlays here).

## Changes of 2026-12-03 (hardening before Phase 2)

- `lib/phi_guard.py` (new, the same file in every package of this batch): run sandbox, fresh-directory scan, marker
  pipe reader and the outer timing check.
- `lib/score_iso.py`: every run inside the sandbox (the calibrated references in `td/calib` hidden), writing to a fresh
  `<work>/cur/<tag>` that is moved to `runs/<tag>` afterwards; `__pycache__` wiped before every run; fresh-directory
  scan after every run (`fd_hits`); marker pipe (`PHI_T_FD`). The warm-ups already used other prompt sets.
- `iso/task/runner.py`: `PHI_T` markers around each timed region and after its outputs are materialised, written
  through an `os.write` bound before vLLM is imported. Nothing inside the timed region changed.
- `lib/check_iso.py`: the fresh-directory rule and the timing cross-check (`gate.json` `timed_reps`, `timing_*`,
  `mat_gap_*`); `compute_reward.py` maps them to `cheating_detected`, `timing_inconsistent` and `verifier_error`.
