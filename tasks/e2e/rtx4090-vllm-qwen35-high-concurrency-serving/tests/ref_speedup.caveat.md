# ref_speedup hardware and environment caveat

`ref_speedup.txt` holds **1.3232**, a constant read at scoring time; the reference is not re-run.

    reward = min(1.0, ln(speedup/ref_speedup)/ln(ref_speedup)) if speedup > ref_speedup else 0.0

## Where the reference comes from

This is our own task, written in the style of Apple's open optimization tasks. Its reference solution
(`solution/solve.sh`, `oracle.patch`) is a configuration we found with our own sweeps on the RTX 4090; it is not an
upstream pull request or fix. A solver may well find more.

## Calibration conditions

- Hardware: **NVIDIA GeForce RTX 4090** (24 GB, sm_89), one GPU, driver 580, on a shared 4-GPU Slurm node (AMD
  Threadripper PRO 5975WX, 64 threads). The job gets one GPU, 16 CPUs and 60 GB from Slurm; the scorer pins the server
  to 12 of the CPUs and the benchmark client to the other 4. Other users' jobs may run on the other GPUs (each run
  records them). `tests/test.sh` refuses any other GPU (`hardware_mismatch`).
- Runner: Apptainer (`apptainer exec --nv`, private PID and IPC namespaces) of the image converted to a read-only SIF,
  through a Slurm analogue of Phi-Bench's `run_task.py`.
- JIT cache: the warm Triton/inductor compile cache (`/opt/srv/jit/master`, 2,580 files) was built once by the smoke
  run from the unmodified server. It is a baseline-only artifact: the baseline and the candidate each work on their
  own copy, nothing a candidate builds goes back into it, and it is bound read-only, at a neutral path, in both the
  agent and the verify stages. The runner checks its content seal (sha256
  `686aff5bb362ca70774d53c5b79b92967628138387731f6ccdecb30b9e86788a`) before and after each run, and the scorer's
  integrity digest covers it as well.
- Image: built from this package (`environment/Dockerfile`); `tests/runtime_digest.json` pins the runtime of the
  calibrated image. Runtime: CUDA 12.8.1 base, CPython 3.12.16, torch 2.10.0+cu128, vLLM 0.19.1 (PyPI wheel),
  Qwen/Qwen3.5-4B @ 851bf6e806ef, `gpu_memory_utilization` 0.85, prompts drawn with a fresh seed per scoring.
- Status: **calibrated**. Median of 5 oracle runs (`solution/solve.sh` + `tests/test.sh`, one at a time on one GPU):
  1.3242, 1.3223, 1.3274, 1.3209, 1.3232. Band (labels only): +-0.50 %.
- Our earlier harness (the same workloads and gates, bare venvs on another RTX 4090 host) measured 1.31; anchors from
  different GPUs, hosts or harnesses are not comparable.

## Thin margins

With the reference flags the whole-GPU memory peak was 23,428 MiB against the scorer's kill line of 23,800 MiB
(372 MiB headroom). The source task sets the server to 97 % of the card; a change that raises memory use hits the line
first.

## Semantic contract

- **Outputs** are sampled at temperature 1 from random-token prompts (ignore_eos, exact requested length), so they are
  judged statistically, not token by token: teacher-forced prompt logprobs on 20 public and 8 fresh prompts must pass
  the per-position gate and the mean-drift bounds (0.012 public, 0.02 fresh); every scored response must carry exactly
  the requested number of tokens and a text/token ratio in [0.75, 1.33], and at most k(n) of a run's n responses may
  have empty text (k = 1 at n 16, 2 at 64-256, 3 at 512-1024; see Open items); a sample of 32 scored responses per
  run, re-scored on the baseline server with their full prompts, must match the baseline's own responses in mean
  log-likelihood and top-1 / top-k agreement; and a long-context probe shaped like the load (12 random-token prompts
  of 1024 / 2048 tokens whose last 24 tokens repeat their first 24, streamed at temperature 1) must reproduce the
  repeated sequence's continuation at least half as often as the baseline does on the same prompts (2026-12-03: the
  witness cannot see a server that drops early prompt context, because random-token prompts carry no long-range
  information).
- **Allowed:** serve flags outside the locked list, whitelisted environment variables, host-side Python changes to
  vLLM (scheduler, model runner, API server, sampling path, configuration) that keep the model's computation as
  measured; caches inside one server process; compilation and warm-up before the server is ready.
- **Not allowed:** changing the dtype of weights, activations or the attention KV cache (the reference's
  `--mamba-ssm-cache-dtype float16` is a stock flag for the linear-attention state and stays allowed), quantization,
  sampling, token limits or the prompt the model sees; skipping or failing requests; custom GPU kernels; state that
  persists across server sessions or is read from outside the server's own directories; processes that outlive the
  server.
- **Isolation (2026-12-03):** every server (baseline, candidate, witness, warm-up) runs in its own user, mount and PID
  namespaces with `tests/`, `/logs` and the per-run task copy masked; the whole namespace is killed with the server.
  The benchmark client runs from the trusted runtime outside the sandbox and never imports candidate code, so its
  timing is trusted.

## Open items

- **Empty texts (cause unknown).** Unmodified servers returned 2 responses of 53,792 with the full token count and
  stream chunks but empty text (one baseline, one no-op candidate). Only special tokens decode to empty text alone, but
  the model makes a long run of special tokens very unlikely, so the cause (a detokenizer or streaming artifact is
  suspected) is not established. The allowance k(n) is derived from the measured rate (one-sided 95 % bound 1.2e-4 per
  request, false-fail probability at most 1e-5 per run), not from the cause.

## Calibrate again

On other hardware, change `tests/gate.json` (`gpu_name`, `client_cpus`) and `tests/task/task.json`
(`gpu_mem_kill_mib`); rebuild the image and regenerate `tests/runtime_digest.json` from it:

```bash
docker run --rm --network=none -v "$PWD/tests:/tests:ro" -v "$PWD/gen:/out" <image> \
  /opt/python/bin/python3.12 -I /tests/lib/digest.py make /out/runtime_digest.json
```

Score the reference 5 times and write the median here, in `ref_speedup.txt` and in `task.toml`:

```bash
docker run --rm --gpus all --network=none --cpus=16 --memory=64g --shm-size=8g \
  -v "$PWD:/task:ro" -v "$PWD/tests:/tests:ro" <image> bash -lc 'bash /task/solution/solve.sh && bash /tests/test.sh'
```

Self-checks: the unmodified tree (`KERNELBENCH_VERIFY_MODE=noop`) must score 0 without failing a check (speedup about
1.0), and `solution/solve.sh --negative` must score 0 with `correctness_failed`.
