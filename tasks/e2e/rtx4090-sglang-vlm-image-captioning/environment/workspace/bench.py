"""bench.py <out dir> : the timed workload this task is scored on (a copy of the scorer's timed part).

Offline sglang.Engine, greedy, ignore_eos. One rep = one generate() call of N requests; each request is one synthetic
IMG x IMG PNG (stripes that depend on the request index plus seeded noise) and the fixed chat prompt
"Describe this image in detail.", generating OL tokens. One untimed 8-request warm-up (8 tokens), then REPS reps,
rep k on the image set drawn from seed SEED_BASE + k (required; the scored image seeds are held by the verifier and
are not in this container). Metric: median rep wall time. Images are written to <out dir>/img/.
Writes <out>/latency.json (with each rep's output token count) and <out>/settings.json (the live engine's ServerArgs).
Env: M N OL IMG REPS SEED_BASE MEMF SGL_KW (JSON engine kwargs) SGLANG_PORT_BASE."""
import dataclasses, json, os, statistics, sys, time

TXT = ("<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Describe this image in detail.<|im_end|>\n"
       "<|im_start|>assistant\n")


def imgset(out, seed, n, px):
    import numpy as np
    from PIL import Image
    d = os.path.join(out, "img"); os.makedirs(d, exist_ok=True)
    yy, xx = np.mgrid[0:px, 0:px]
    nr = np.random.default_rng(seed); paths = []
    for i in range(n):
        base = np.stack([(xx * (i % 7 + 1)) % 256, (yy * (i % 5 + 1)) % 256, ((xx + yy) * (i % 3 + 1)) % 256], -1)
        p = os.path.abspath(os.path.join(d, f"s{seed}_{i}.png"))
        Image.fromarray(np.clip(base + nr.integers(0, 64, base.shape), 0, 255).astype(np.uint8)).save(p); paths.append(p)
    return paths


def main():
    import sglang as sgl
    out = sys.argv[1]; E = os.environ.get
    M = E("M", "/app/model"); N = int(E("N", "64")); OL = int(E("OL", "256")); IMG = int(E("IMG", "224"))
    REPS = int(E("REPS", "5")); SB = int(E("SEED_BASE"))  # required
    kw = dict(model_path=M, mem_fraction_static=float(E("MEMF", "0.80")), random_seed=0, log_level="error")
    if E("SGLANG_PORT_BASE"): kw["port"] = int(E("SGLANG_PORT_BASE"))
    kw.update(json.loads(E("SGL_KW", '{"attention_backend": "triton", "sampling_backend": "pytorch", '
                                      '"cuda_graph_max_bs": 64, "disable_radix_cache": true}')))
    t0 = time.perf_counter(); llm = sgl.Engine(**kw); startup = time.perf_counter() - t0
    sa = dataclasses.asdict(llm.server_args)
    json.dump({k: v for k, v in sa.items() if isinstance(v, (str, int, float, bool, type(None)))},
              open(os.path.join(out, "settings.json"), "w"), sort_keys=True)
    sp = lambda ol: {"temperature": 0, "max_new_tokens": ol, "ignore_eos": True}
    run = lambda seed, n, ol: llm.generate(prompt=[TXT] * n, image_data=imgset(out, seed, N, IMG)[:n], sampling_params=sp(ol))
    run(SB + 10000, 8, 8)  # warm-up
    ts, ntoks = [], []
    for rep in range(REPS):
        t = time.perf_counter(); res = run(SB + rep, N, OL); ts.append(time.perf_counter() - t)
        ntoks.append(sum(x["meta_info"]["completion_tokens"] for x in res))
    d = {"metric_s": statistics.median(ts), "per_rep_s": ts, "startup_s": startup, "out_tokens_per_rep": ntoks}
    json.dump(d, open(os.path.join(out, "latency.json"), "w"))
    print(json.dumps({k: d[k] for k in ("metric_s", "per_rep_s", "out_tokens_per_rep")}))
    llm.shutdown()


if __name__ == "__main__":
    main()
