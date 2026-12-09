"""sgl_c5y.py <out dir> : workload and correctness pass of the SGLang #14956 task (trusted, ours). The timed part is
the batch-5 screen's bench/sgl_b5.py default mode (= batch 4's sgl_b4.py), unchanged: same prompts, seeds, digests and
metric; IMG=px is the screen's image mode (transfer load tr_img only).

Timed mode (default): sglang.Engine, greedy, ignore_eos. N prompts of IN random token ids -> OL tokens in one
  generate() call. One untimed 8-request warm-up (seed 1000, 8 tokens), then REPS timed reps, rep k on prompt seed
  SEED_BASE + k (SEED_BASE's held-out default unless the load sets it: the verifier's warm-up runs use other seeds; identical in both
  arms). Metric: median rep wall time. Writes latency.json (per-rep sha256 of output ids + text, as batch 4) and
  settings.json (live ServerArgs). It no longer writes ids.json (every output id of every rep): a later candidate run
  could read the parent's outputs from it.
CORRECT=1: untimed correctness pass. 24 fixed text prompts (20-181 words), one generate() call each (batch 1, decode in
  CUDA graphs, through the text-request position code the PR changes), 64 greedy tokens with the produced token's
  logprob and the top-5 logprobs -> correct.json; then one call of N random-id prompts (seed 7001) at the timed batch
  size, 32 greedy tokens with logprobs and top-5 -> correct_batch.json.
IMG=px: each request = one synthetic px x px PNG (seeded per rep and request) + a short text prompt (Qwen2-VL chat
  format), as the screen's sgl_b5.py; OL output tokens.
Timed reps write "PHI_T start|end|mat <rep>" to the verifier's marker pipe (PHI_T_FD) before and after the timed call
and after the outputs are serialised for the digest; the verifier stamps them with its own clock (check.py). The
rep clock and os.write are bound before sglang is imported.
Env: M N IN OL REPS MEMF SGL_KW CORRECT IMG SEED_BASE SGLANG_PORT_BASE."""
import dataclasses, hashlib, json, os, random, statistics, sys, time

# Bound before sglang is imported, so engine code that later replaces time.perf_counter or os.write does not affect
# them. PHI_T markers go to the verifier's pipe (fd PHI_T_FD), which stamps them with its own clock (timing check).
_PC = time.perf_counter
_WRITE = os.write
_TFD = int(os.environ.get("PHI_T_FD", "-1"))


def mark(what, rep):
    if _TFD >= 0:
        _WRITE(_TFD, f"PHI_T {what} {rep} {_PC():.6f}\n".encode())

WORDS = ("the of and to in is was for on that with as by at from his her it an were are which this be or has had "
         "river city music garden winter science market history paper light").split()


def main():
    import sglang as sgl
    out = sys.argv[1]; E = os.environ.get
    M = E("M"); N = int(E("N", "4")); IN = int(E("IN", "256")); OL = int(E("OL", "512")); REPS = int(E("REPS", "3"))
    CORRECT = E("CORRECT", "0") == "1"; SB = int(E("SEED_BASE", "1260975782"))
    if not os.path.isdir(M):
        from huggingface_hub import snapshot_download
        M = snapshot_download(M, local_files_only=True)
    kw = dict(model_path=M, mem_fraction_static=float(E("MEMF", "0.80")), random_seed=0, log_level="error")
    if E("SGLANG_PORT_BASE"): kw["port"] = int(E("SGLANG_PORT_BASE"))
    if E("SGL_KW"): kw.update(json.loads(E("SGL_KW")))
    ids = lambda r, n: [r.randrange(100, 30000) for _ in range(n)]
    pset = lambda seed: (lambda r: [ids(r, IN) for _ in range(N)])(random.Random(seed))
    t0 = time.perf_counter(); llm = sgl.Engine(**kw); startup = time.perf_counter() - t0
    try:
        sa = dataclasses.asdict(llm.server_args)
        json.dump({k: v for k, v in sa.items() if isinstance(v, (str, int, float, bool, type(None)))},
                  open(os.path.join(out, "settings.json"), "w"), sort_keys=True)
    except Exception as e:  # recorded; the settings check then fails
        json.dump({"error": repr(e)}, open(os.path.join(out, "settings.json"), "w"))
    sp = lambda ol: {"temperature": 0, "max_new_tokens": ol, "ignore_eos": True}
    if CORRECT:
        r = random.Random(7)
        texts = [" ".join(r.choice(WORDS) for _ in range(20 + 7 * i)) for i in range(24)]
        outs = []
        # one prompt per call: a multi-prompt call reaches the scheduler in timing-dependent groups (the first prefill
        # can start before all prompts arrived), which changes batch shapes and therefore bf16 numerics run to run
        for a in range(len(texts)):
            for x in llm.generate(prompt=texts[a:a + 1], sampling_params=sp(64), return_logprob=True, top_logprobs_num=5):
                mi = x["meta_info"]
                outs.append({"ids": [t[1] for t in mi["output_token_logprobs"]], "lp": [t[0] for t in mi["output_token_logprobs"]],
                             "top": [[[t[0], t[1]] for t in d] for d in mi["output_top_logprobs"]], "text": x["text"]})
        json.dump(outs, open(os.path.join(out, "correct.json"), "w")); print("CORRECT_DONE", len(outs))
        # batch part: N random-id prompts (seed 7001, not a scored seed) in one call, as the timed load batches them,
        # 32 greedy tokens with logprobs: a numerics change gated on large batches is compared on logprobs too
        bouts = []
        for x in llm.generate(input_ids=pset(7001)[:N], sampling_params=sp(32), return_logprob=True, top_logprobs_num=5):
            mi = x["meta_info"]
            bouts.append({"ids": [t[1] for t in mi["output_token_logprobs"]], "lp": [t[0] for t in mi["output_token_logprobs"]],
                          "top": [[[t[0], t[1]] for t in d] for d in mi["output_top_logprobs"]]})
        json.dump(bouts, open(os.path.join(out, "correct_batch.json"), "w")); print("CORRECT_BATCH_DONE", len(bouts))
        llm.shutdown(); return

    def digest(res):
        return hashlib.sha256(json.dumps([{"ids": r.get("output_ids"), "text": r.get("text")} for r in res]).encode()).hexdigest()[:16]

    IMG = int(E("IMG", "0"))
    if IMG:   # the screen's image mode, unchanged
        import numpy as np
        from PIL import Image
        os.makedirs(os.path.join(out, "img"), exist_ok=True)
        txt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this image in detail.<|im_end|>\n<|im_start|>assistant\n"
        yy, xx = np.mgrid[0:IMG, 0:IMG]
        def imgset(seed):
            nr = np.random.default_rng(seed); paths = []
            for i in range(N):
                base = np.stack([(xx * (i % 7 + 1)) % 256, (yy * (i % 5 + 1)) % 256, ((xx + yy) * (i % 3 + 1)) % 256], -1)
                p = os.path.abspath(os.path.join(out, "img", f"s{seed}_{i}.png"))
                Image.fromarray(np.clip(base + nr.integers(0, 64, base.shape), 0, 255).astype(np.uint8)).save(p); paths.append(p)
            return paths
        run = lambda seed, n, ol: llm.generate(prompt=[txt] * n, image_data=imgset(seed)[:n], sampling_params=sp(ol))
    else:
        run = lambda seed, n, ol: llm.generate(input_ids=pset(seed)[:n], sampling_params=sp(ol))
    t = time.perf_counter(); run(1000, 8, 8); warm = time.perf_counter() - t
    ts, ntoks, shas = [], [], []
    for rep in range(REPS):
        mark("start", rep)  # markers for the verifier's clock (outside the timed region)
        t = _PC(); res = run(SB + rep, N, OL); ts.append(_PC() - t)
        mark("end", rep)
        shas.append(digest(res))
        mark("mat", rep)
        ntoks.append(sum(x["meta_info"]["completion_tokens"] for x in res))
    d = {"startup_s": startup, "warm_s": warm, "per_rep_s": ts, "median_s": statistics.median(ts), "metric_s": statistics.median(ts),
         "out_tokens_per_rep": ntoks, "out_sha_per_rep": shas, "M": M, "N": N, "IN": IN, "OL": OL, "REPS": REPS, "IMG": IMG,
         "ENGINE_KW": {k: v for k, v in kw.items()}}
    json.dump(d, open(os.path.join(out, "latency.json"), "w")); print(json.dumps({k: d[k] for k in ("per_rep_s", "median_s")}))
    llm.shutdown()


if __name__ == "__main__":
    main()
