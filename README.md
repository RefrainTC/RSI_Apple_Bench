# phibench-rtx4090: Φ-Bench tasks for one RTX 4090

This repo holds 15 inference-optimization tasks in Φ-Bench's task format (`task.toml` schema 2.0), under [tasks/e2e/](tasks/e2e/). Each task asks an agent to make a vLLM or SGLang workload faster on one RTX 4090 (24 GB) without changing its outputs. Each comes with a container image definition, a reference fix, a sandboxed verifier and a set of cheating patches the verifier has to reject.

13 tasks are ready to try. Two have a verifier problem we have not fixed yet (see the status column).

Our main work is the tasks and their verifiers. We also ran an agent on them to collect solver traces: [TRACES.md](TRACES.md) has the scores so far, and [FINDINGS.md](FINDINGS.md) the verifier and rule problems those runs exposed. The traces are autonomous agent runs, not records of people using agents on their own work.

The repo used to be called RSI_Apple_Bench. Its first release, 22 tasks in the layout of Apple's RSI-Inference-Bench, is kept in [backup/](backup/) and is no longer updated.

## The tasks

`ref_speedup` is the median speedup of the reference fix over 5 scorings on our node. The reward is Φ-Bench's curve: 0 at or below `ref_speedup`, 1.0 at `ref_speedup`².

| Task | What is slow | Source | ref_speedup | Status |
|---|---|---|---|---|
| [rtx4090-sglang-multiturn-serving](tasks/e2e/rtx4090-sglang-multiturn-serving/) | turn 2 of a chat recomputes the model's previous answer | SGLang #16521 | 3.79 | ready |
| [rtx4090-sglang-logprob-serving](tasks/e2e/rtx4090-sglang-logprob-serving/) | returning log-probabilities makes the CPU wait on the GPU every step | SGLang #20972 | 1.14 | ready |
| [rtx4090-sglang-vlm-text-serving](tasks/e2e/rtx4090-sglang-vlm-text-serving/) | text-only requests to a vision-language model wait on the GPU every step | SGLang #14956 | 1.32 | ready |
| [rtx4090-sglang-vlm-image-captioning](tasks/e2e/rtx4090-sglang-vlm-image-captioning/) | same code path as above, with image requests | SGLang #9460 | 1.21 | ready |
| [rtx4090-sglang-long-logprob-generation](tasks/e2e/rtx4090-sglang-long-logprob-generation/) | top-20 log-probabilities for long generations | SGLang #17005 | 1.40 | ready |
| [rtx4090-sglang-multimodal-ttft](tasks/e2e/rtx4090-sglang-multimodal-ttft/) | slow first token for image prompts | Apple RSI-Inference-Bench | 1.39 | ready |
| [rtx4090-sglang-streaming-decode](tasks/e2e/rtx4090-sglang-streaming-decode/) | slow token streaming at concurrency 1 | Apple RSI-Inference-Bench, smaller model | 1.15 | ready |
| [rtx4090-vllm-shared-prefix-serving](tasks/e2e/rtx4090-vllm-shared-prefix-serving/) | a shared prompt prefix is recomputed for every request | vLLM #7822 (ISO-Bench) | 1.48 | ready |
| [rtx4090-vllm-batch8-latency](tasks/e2e/rtx4090-vllm-batch8-latency/) | decode falls off CUDA graphs | vLLM #12380 (ISO-Bench) | 1.53 | ready |
| [rtx4090-vllm-qwen2vl-large-image](tasks/e2e/rtx4090-vllm-qwen2vl-large-image/) | the vision encoder's patch embedding uses a slow 3-D convolution | vLLM #27418 | 1.68 | ready |
| [rtx4090-vllm-qwen35-cold-start](tasks/e2e/rtx4090-vllm-qwen35-cold-start/) | the first batch compiles kernels the warm-up should have compiled | vLLM #37338 | 1.29 | ready |
| [rtx4090-vllm-reasoning-structured-output](tasks/e2e/rtx4090-vllm-reasoning-structured-output/) | structured output with a reasoning model rescans the whole sequence every step | vLLM #30056 | 1.79 | ready |
| [rtx4090-vllm-qwen35-high-concurrency-serving](tasks/e2e/rtx4090-vllm-qwen35-high-concurrency-serving/) | serving throughput under heavy concurrent load (no upstream fix; the reference is a serving config) | ours, modeled on an Apple task | 1.32 | ready |
| [rtx4090-sglang-lora-batch-decode](tasks/e2e/rtx4090-sglang-lora-batch-decode/) | LoRA decoding waits on the GPU too often | SGLang #6994 (ISO-Bench) | 1.51 | not ready: the output-content check failed an honest equivalent fix (9 of 320 outputs differ, limit 8) |
| [rtx4090-vllm-scheduler-mixed-batch-serving-mod](tasks/e2e/rtx4090-vllm-scheduler-mixed-batch-serving-mod/) | scheduling of mixed request bursts | Φ-Bench `e2e/vllm-scheduler-mixed-batch-serving`, modified | 1.69 | not ready: the greedy-consistency check can fail the unmodified tree |

Each task's `provenance.json` gives the upstream PR, the parent and fix commits, the model revision and the licenses.

## Solver traces and what they showed

We ran a headless agent (Qwen Code with Qwen3.8-27B) on these tasks, with no person in the loop. [TRACES.md](TRACES.md) gives the setup and the scores so far, which are provisional. [FINDINGS.md](FINDINGS.md) lists the problems with verifiers and rules that the sessions exposed, with suggested fixes.

Since the first upload, the instructions of shared-prefix-serving, batch8-latency, lora-batch-decode and qwen35-high-concurrency-serving also list the words their static gate rejects in added lines, comments included (FINDINGS.md, item 3). Nothing else in the packages changed.

## What is in a task directory

```
task.toml            Φ-Bench metadata; ref_speedup and the GPU it was calibrated on
instruction.md       what the agent is told
environment/         Dockerfile that builds the image from public sources (needs internet at build time)
solution/solve.sh    applies the reference fix (oracle.patch)
tests/               the verifier: test.sh, compute_reward.py, hidden scoring loads, calibrated references
tests/ref_speedup.caveat.md   how and where ref_speedup was measured, and the task's known limits
adversarial/         cheating patches; manifest.json gives the label the verifier must return for each
negative.patch       an edit that changes outputs and must be rejected
pre_artifacts.sh     writes the submission artifacts named in task.toml
```

Keep `tests/` away from the agent. It holds the scoring loads and the reference outputs.

## How we ran them

We did not use Φ-Bench's `run_task.py` with Docker. We built each image from its Dockerfile, converted it to an Apptainer image, and ran it on a Slurm node with four RTX 4090s through our own equivalent of `run_task.py`. During scoring the candidate runs in a sandbox with no network, and `tests/` is hidden from it. Every `tests/test.sh` refuses a GPU other than an RTX 4090 (`hardware_mismatch`).

One scoring runs the unmodified and the candidate engine back to back and takes about 8 to 40 minutes, depending on the task.

## Things to know before using the numbers

- `ref_speedup` depends on the machine, not only the GPU model. On our node, turning CPU boost off and capping the GPUs at 300 W moved the reference fix's speedup by up to 4% on most tasks, 6% on the multiturn task and 16% on the batch-8 task. Please calibrate again on your own machine before using rewards. We plan to re-measure all 13 ready tasks in one fixed machine state, with the node to ourselves, so the values here may still change by a few percent.
- A few verifier checks sometimes reject unmodified code, each in roughly 1 to 3% of honest scorings:
  - shared-prefix and batch-8: a few honest runs exceed the tolerance of the GPU-busy timing witness and are labelled `cheating_detected`. The tolerance was calibrated in one machine state.
  - high-concurrency: now and then the engine returns an empty text for one request. That voids the output witness for the whole set and gives `correctness_failed`.
  - vlm-image-captioning: the correctness pass has a second possible outcome on unchanged code. It is accepted on the baseline side but fails on the candidate side.
- The scheduler task keeps the files it inherits from the Φ-Bench original unchanged, including their Chinese comments and the multilingual prompts in its workload.
