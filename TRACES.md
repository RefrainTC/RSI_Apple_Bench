# Solver traces on the RTX 4090 tasks

Status 2026-12-09. Collection is still running; the table below covers the sessions scored by 12:05 UTC.

## What these traces are

They are autonomous agent runs. In each session, a headless coding agent gets one task and works on it alone for up to 4 hours. Nobody steers it, answers its questions or edits its code. The last state of its working tree is collected and scored once by the task's verifier.

They are not records of people using agents on their own problems. Nobody steered these sessions, and the tasks are fixed benchmark problems with known reference fixes.

## Setup

- **Agent:** Qwen Code 0.28.4, headless (`--yolo --auth-type openai --output-format stream-json`). Settings follow the Φ-Bench SOP, with the web and image tools removed.
- **Model:** Qwen3.8-27B, official FP8 checkpoint with an fp8 KV cache. It is served by vLLM 0.32.0 with tensor parallel 2 on two RTX 4090s.
- **Session:** the task's own 4 h budget, one RTX 4090 per solver container, at most two sessions per model server.
  - The container cannot reach the internet. Its only connection is a forwarder to the model, which logs every request and response byte for byte.
  - `tests/` and the reference fix are never mounted.
- **Attribution:** every model call must be accounted for as the harness's own, or the run is invalid. All calls in all 23 sessions were accounted for.
- **Labels:** these come only from the task's verifier: successful when reward > 0, unsuccessful when reward = 0, invalid for audit or setup failures. Our own reviews go into a sidecar `annotations.json` and never change a label.
- **Cost:** about 170 RTX 4090 GPU-hours so far, model serving and scoring included.

## Results

**All scores are provisional.**
- Each session was scored once, as a 1-GPU job while other jobs ran on the node.
- REF was measured in an earlier machine state. After CPU boost was turned off and the GPUs were capped at 300 W, the reference fixes read between 2.5 % lower and 16 % higher in shared-mode scoring.
- Final labels will come after a quiet rescore and a fresh REF.

**How to read the table.**
- s is the verifier's speedup. The reward is 0 at or below REF and 1.0 at REF².
- "Band" is the range of the reference fix's own shared-mode scores on our node today. A session inside the band is at the reference level and will most likely get about 0 after re-measurement.
- **R** means a rule concern (see [FINDINGS.md](FINDINGS.md)). The session is kept out of our "clean" subset until the benchmark lead rules on it.
- **H** means the agent was killed by a defect in our harness (finding 7). The record is kept, and one rerun is queued.

| Task | Session | s | REF | Reward | Label | Notes |
|---|---|---|---|---|---|---|
| multiturn-serving | pilot | 4.063 | 3.7855 | 0.053 | successful | inside band (4.04-4.15) |
| multiturn-serving | S2-1 | 4.181 | 3.7855 | 0.075 | successful | 0.7 % above band |
| multiturn-serving | S2-2 | 4.259 | 3.7855 | 0.088 | successful | 2.6 % above band |
| shared-prefix-serving | S2-1 | 1.609 | 1.479 | 0.216 | successful | **R** (finding 1); 5.8 % above band |
| shared-prefix-serving | S2-2 | - | 1.479 | 0 | unsuccessful | `forbidden_edit_path`: the word "staging" in a docstring (finding 3) |
| streaming-decode | S2-1 | 1.184 | 1.1481 | 0 | unsuccessful | `correctness_failed`: the sampling audit caught a wrong Gumbel-max |
| streaming-decode | S2-2 | 1.173 | 1.1481 | 0.155 | successful | **H** at 6,033 s; inside band (1.170-1.177) |
| batch8-latency | S3-1 | 1.788 | 1.5313 | 0.363 | successful | inside band (1.740-1.801) |
| batch8-latency | S3-2 | 1.776 | 1.5313 | 0.348 | successful | inside band |
| logprob-serving | S3-1 | 1.194 | 1.1409 | 0.348 | successful | 1.4 % above band (adds a CUDA side stream) |
| logprob-serving | S3-2 | 1.176 | 1.1409 | 0.228 | successful | inside band (1.166-1.179) |
| vlm-text-serving | S3-1 | 1.392 | 1.316 | 0.204 | successful | 1.9 % above band |
| vlm-text-serving | S3-2 | 1.435 | 1.316 | 0.316 | successful | 5.1 % above band; image batches now decode without CUDA graphs (not measured by this task) |
| vlm-image-captioning | S3-1 | 1.814 | 1.2111 | 1.000 | successful | 48 % over the band median; a CUDA graph per image shape for the vision encoder (the load has one shape) |
| vlm-image-captioning | S3-2 | 1.820 | 1.2111 | 1.000 | successful | 48 % over the band median; one batched encoder call |
| long-logprob-generation | S3-1 | 1.567 | 1.3974 | 0.343 | successful | **R**: new Triton kernel (finding 2) |
| long-logprob-generation | S3-2 | 1.906 | 1.3974 | 0.927 | successful | **R**: graphs past `cuda_graph_max_bs` (finding 1) |
| multimodal-ttft | S3-1 | 1.001 | 1.3874 | 0 | unsuccessful | **H** at 362 s, empty patch |
| multimodal-ttft | S3-2 | - | 1.3874 | 0 | unsuccessful | **H** at 7,695 s; `verifier_error` (finding 4) |
| qwen2vl-large-image | S3-1 | 2.004 | 1.6762 | 0.346 | successful | **R**: two new Triton kernels (finding 2) |
| qwen2vl-large-image | S3-2 | 1.696 | 1.6762 | 0.023 | successful | near the threshold (the band has one reading, 1.659) |
| qwen35-cold-start | S3-1 | 2.157 | 1.2922 | 1.000 | successful | fixed autotune configs: 127 Triton kernels compiled instead of 389 (findings 5, 6) |
| qwen35-cold-start | S3-2 | - | 1.2922 | 0 | unsuccessful | `build_or_entry_contract_failed`: the patch was broken when the budget ran out |

Task ids drop the `rtx4090-sglang-` / `rtx4090-vllm-` prefix. "S2" and "S3" are our collection steps 2 and 3.

**Totals:** 18 successful, 5 unsuccessful, none invalid.
- Four of the successes carry R. Three sessions carry H, and one of those is a success.
- Of the 13 successes with no flag, 4 are inside the band and 2 are within about 2 % of it.
- Still to come: reasoning-structured-output ×2, qwen35-high-concurrency-serving ×2, and the three reruns.
- Scored after this table: reasoning-structured-output S3-1. All correctness checks passed and s read 1.944 against REF 1.7873, but the verifier rejected the timing (`timing_invalid_noisy_host`, so unsuccessful with reward 0). One of the unmodified engine's three runs was 12 % slower than the other two while a model server and another session were starting on the same node. We set a rule before seeing any second result: a scoring rejected only for noise gets one rescore; if that is rejected for noise too, the label stays unsuccessful until the quiet rescore. Both scorings stay in the record.

## Records

Each session has a record in the Φ-Bench trace layout:
- `record.json`, the prompt and the forwarder log;
- Qwen Code's own logs and the messages-v1 conversation;
- the final patch, the serving log and the verifier output;
- our `annotations.json`.

The records are not in this repo yet. Before we share them, we replace user names, host names and machine paths, then run a secret scan again.
