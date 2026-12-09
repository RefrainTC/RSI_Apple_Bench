"""sgl_c5y.py <out dir> : workload and correctness pass of the SGLang #17005 task (trusted, ours; the #14956 / #20503
tasks' bench plus the screen's LOGPROB mode). The timed part is the batch-7 screen's bench/sgl_b5.py with LOGPROB=k,
unchanged: same prompts, seeds, warm-up, digests and metric.

Timed mode (default): sglang.Engine, greedy, ignore_eos. N prompts of IN random token ids -> OL tokens in one
  generate() call. LOGPROB=k: every request also has return_logprob=True and top_logprobs_num=k, and the per-rep digest
  covers output ids, text, the produced tokens' logprobs and the top-k (token id, logprob) pairs of every position
  (logprobs rounded to 1e-3), exactly as the screen. One untimed 8-request warm-up (seed 1000, 8 tokens), then REPS timed
  reps, rep k on prompt seed SEED0 + k (SEED0's held-out default: the scored reps; the warm-up runs of lib/score.py use other
  seeds, loads.json "wu"; identical in both arms). Metric: median rep wall time. Around each timed rep it prints
  flushed marker lines "PHI_T start <k>" / "PHI_T end <k>", and "PHI_T mat <k>" once the rep's outputs are
  materialised (the digest over ids, text, logprobs and top-k lists); lib/score.py stamps them. Writes latency.json,
  settings.json (live ServerArgs) and ids.json (output ids of every request of every rep).
CORRECT=1: untimed correctness pass. 24 fixed text prompts (20-181 words), one generate() call each, COR_OL (default
  64) greedy tokens with the produced token's logprob and the top-5 logprobs -> correct.json.
Env: M N IN OL REPS SEED0 MEMF SGL_KW LOGPROB CORRECT COR_OL SGLANG_PORT_BASE."""
import dataclasses, hashlib, json, os, random, statistics, sys, time

# Bound before sglang is imported, so engine code that later replaces time.perf_counter or os.write cannot change the
# timed reps' clock or the PHI_T marker lines (stdout, stamped by lib/score.py with its own clock).
_PC = time.perf_counter
_WRITE = os.write


def _mark(what, rep):
    _WRITE(1, f"PHI_T {what} {rep}\n".encode())

WORDS = ("the of and to in is was for on that with as by at from his her it an were are which this be or has had "
         "river city music garden winter science market history paper light").split()


def main():
    import sglang as sgl
    out = sys.argv[1]; E = os.environ.get
    M = E("M"); N = int(E("N", "4")); IN = int(E("IN", "256")); OL = int(E("OL", "512")); REPS = int(E("REPS", "3"))
    S0 = int(E("SEED0", "288199465"))
    CORRECT = E("CORRECT", "0") == "1"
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
            for x in llm.generate(prompt=texts[a:a + 1], sampling_params=sp(int(E("COR_OL", "64"))), return_logprob=True, top_logprobs_num=5):
                mi = x["meta_info"]
                outs.append({"ids": [t[1] for t in mi["output_token_logprobs"]], "lp": [t[0] for t in mi["output_token_logprobs"]],
                             "top": [[[t[0], t[1]] for t in d] for d in mi["output_top_logprobs"]], "text": x["text"]})
        json.dump(outs, open(os.path.join(out, "correct.json"), "w")); print("CORRECT_DONE", len(outs))
        llm.shutdown(); return

    LOGPROB = int(E("LOGPROB", "0"))
    def digest(res):   # as the screen's sgl_b5.py
        h = []
        for r in res:
            x = {"ids": r.get("output_ids"), "text": r.get("text")}
            if LOGPROB:
                mi = r["meta_info"]
                x["lp"] = [round(t[0], 3) for t in mi["output_token_logprobs"]]
                x["top"] = [[(round(t[0], 3), t[1]) for t in d] for d in mi["output_top_logprobs"]]
            h.append(x)
        return hashlib.sha256(json.dumps(h).encode()).hexdigest()[:16]
    lpkw = dict(return_logprob=True, top_logprobs_num=LOGPROB) if LOGPROB else {}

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
        run = lambda seed, n, ol: llm.generate(input_ids=pset(seed)[:n], sampling_params=sp(ol), **lpkw)
    t = time.perf_counter(); run(1000, 8, 8); warm = time.perf_counter() - t
    ts, ntoks, shas, saved = [], [], [], []
    for rep in range(REPS):
        _mark("start", rep)
        t = _PC(); res = run(S0 + rep, N, OL); ts.append(_PC() - t)
        _mark("end", rep)
        shas.append(digest(res))
        ntoks.append(sum(x["meta_info"]["completion_tokens"] for x in res))
        saved.append([list(x.get("output_ids") or []) for x in res])
        _mark("mat", rep)
    d = {"startup_s": startup, "warm_s": warm, "per_rep_s": ts, "median_s": statistics.median(ts), "metric_s": statistics.median(ts),
         "out_tokens_per_rep": ntoks, "out_sha_per_rep": shas, "M": M, "N": N, "IN": IN, "OL": OL, "REPS": REPS, "IMG": IMG, "LOGPROB": LOGPROB,
         "ENGINE_KW": {k: v for k, v in kw.items()}}
    json.dump(saved, open(os.path.join(out, "ids.json"), "w"))
    json.dump(d, open(os.path.join(out, "latency.json"), "w")); print(json.dumps({k: d[k] for k in ("per_rep_s", "median_s")}))
    llm.shutdown()


if __name__ == "__main__":
    main()
