# What the traces showed about the tasks and the verifiers

Status 2026-12-09. These are problems we ran into while collecting [solver traces](TRACES.md) on our RTX 4090 tasks. Most of them are about Φ-Bench's verifiers and rules, not about the agent. Each one comes with the fix we would suggest. Session names refer to the table in TRACES.md.

## 1. The settings read-back misses code that changes what a setting does

Several tasks check that the engine's live settings (SGLang `ServerArgs`, vLLM's resolved config) equal the unmodified engine's, so that engine arguments and their defaults cannot change. Two sessions kept every value but changed its effect:

- **long-logprob-generation S3-2.** `get_batch_sizes_to_capture` now extends the decode CUDA-graph ladder up to `max_running_requests` and ignores `cuda_graph_max_bs`.
  - The setting still reads 24, but graphs are captured up to 256.
  - The load decodes 192 requests at once, so these graphs are the session's main gain.
  - An explicit `--cuda-graph-max-bs` would be ignored too.
- **shared-prefix-serving S2-1.** With prefix caching on, the scheduler charges a prompt only its uncached tokens against `max_num_batched_tokens`. The value still reads 8192, but once the shared prefix is cached, many more prompts fit in each prefill step.
  - This one is arguable, because newer vLLM versions count tokens the same way.
  - We have not shown that it is the main lever.

We keep the verifier's label on both and leave them out of our clean subset until the benchmark lead rules.

**Suggested fix:** also compare behaviour taken from the server log with the unmodified run, for example the captured graph sizes and the number of prompts per prefill step.

## 2. The kernel ban is enforced in only 3 of our 13 ready tasks

Eight instructions say "No new CUDA, Triton or C++ code", with no gate behind the sentence:
- multiturn-serving, logprob-serving, vlm-text-serving, vlm-image-captioning, long-logprob-generation;
- qwen2vl-large-image, qwen35-cold-start, reasoning-structured-output.

Only batch8-latency, shared-prefix-serving and qwen35-high-concurrency-serving run a gate that rejects added kernel code. The two streaming and multimodal tasks have no ban.

Two sessions added Triton kernels and passed:
- long-logprob-generation S3-1: a fused KV-store kernel;
- qwen2vl-large-image S3-1: a flash-attention kernel for the vision encoder and a fused activation.

**Suggested fix:** port the existing kernel gate to the other eight tasks, or drop the sentence.

## 3. A lexical gate rejected an honest patch for one word in a docstring

The static gate of shared-prefix-serving, batch8-latency, lora-batch-decode and qwen35-high-concurrency-serving matches a word list (`staging`, `manifest`, `harness`, `oracle`, ...) in every added line, comments and docstrings included. Session S2-2 of shared-prefix-serving was rejected as `forbidden_edit_path` for "A persistent pinned staging buffer" in a docstring. The solver had never been shown the list.

**Fix applied in this repo:** the four instructions now list the words. We reran the gate on 46 control patches and its verdicts did not change. The gate itself is unchanged.

## 4. `verifier_error` is reported when the candidate fails to start

In multimodal-ttft S3-2 the server died on the solver's own unfinished debug code, and the run was reported as `verifier_error`. That name points at the verifier, not at the patch.

**Suggested fix:** report a candidate-side reason, such as `build_or_entry_contract_failed`.

## 5. A hidden caveat in cold-start is stricter than the visible rule

`tests/ref_speedup.caveat.md` allows only "autotuning that cannot change the result". The agent never sees that file.

Session S3-1 replaced the autotune lists of six existing FLA Triton kernels with one fixed config each. That moved the teacher-forced gap from 0 to 0.0625 nat, well inside the visible tolerance of 1.0 nat, so we count it as allowed.

**Suggested fix:** make the two texts agree.

## 6. Configs tuned on one GPU apply on every GPU

The fixed configs in qwen35-cold-start S3-1 were picked on an RTX 4090, but the patch applies them on any GPU and may cost steady-state speed elsewhere. This is a concrete case for scoring the same patch on a second GPU type, against that GPU's own reference.

## 7. Harness: do not pass the prompt as a command-line argument

Our harness passed the task prompt as an argument to `timeout` and to the agent's CLI. The Φ-Bench Qwen Code run spec does the same.

Solvers often stop their dev servers with `pkill -f sglang.launch_server` or `ps | grep ... | xargs kill`. Those commands also matched the agent's own command line, which contains the prompt, and killed it. This happened in 3 of 23 sessions.

We now pass the prompt on stdin and keep the session's settings off the wrapper's command line. The only visible difference is that the first message gains three trailing newlines. After the change, `pkill -f` on prompt words left the agent alive.

## 8. Nothing caps a session's disk use

`storage_mb` is set in `task.toml`, but neither our runner nor the vendored `run_task.py` enforces it. `run_task.py` sets `--cpus` and `--memory` only. One crashed vLLM dev run wrote an 11 GB dump into a session's temp directory.

**Suggested fix:** cap the writable space at `storage_mb`.

## 9. Known false alarms

Some verifiers reject an honest scoring about 1-3 % of the time. They are listed per task in [README.md](README.md).
