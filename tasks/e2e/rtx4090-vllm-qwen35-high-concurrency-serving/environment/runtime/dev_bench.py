"""dev_bench.py : time your workspace on the GPU (a DEV ESTIMATE, not the score).

  bash /app/dev_bench.sh --wl IN:OUT:CONC:N [--wl ...] [--paired] [--seed S]

Starts a server from /app/workspace (submission/extra_args.txt, submission/env.txt, repo/vllm on PYTHONPATH in front
of the installed package, compiled extensions linked from it), with the locked flags of the instruction, runs one
short warm-up and then each --wl once with `vllm bench serve` (random-token prompts, --ignore-eos, temperature 1),
and prints the request throughput. --paired then does the same with the unmodified starting point and prints the
ratios. The workloads, prompt counts and seeds are yours to choose; nothing here is the scored load, and no output
check, reference or anchor is shown. Differences of 1-2 % between runs are noise.
"""
import argparse, json, os, random, shutil, socket, subprocess, sys, time, urllib.request
from pathlib import Path

VENV = Path("/opt/srv/venv")
SP = VENV / "lib/python3.12/site-packages/vllm"
MODEL = "/opt/srv/models/qwen3.5-4b"
NAME = "qwen3.5-4b"
LOCKED = ["--max-model-len", "16384", "--gpu-memory-utilization", "0.85", "--no-enable-prefix-caching",
          "--tensor-parallel-size", "1", "--dtype", "auto", "--seed", "0", "--kv-cache-dtype", "auto"]


def parse(stage):
    args, env = [], {}
    for ln in (stage / "submission/extra_args.txt").read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#"):
            t = ln.split(None, 1)
            args += t[:1] + ([t[1].strip()] if len(t) > 1 else [])
    for ln in (stage / "submission/env.txt").read_text().splitlines():
        ln = ln.strip()
        if ln and not ln.startswith("#") and "=" in ln:
            k, v = ln.split("=", 1)
            env[k.strip()] = v.strip()
    return args, env


def overlay(stage, out):
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(stage / "repo/vllm", out / "vllm", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for so in SP.rglob("*.so"):
        t = out / "vllm" / so.relative_to(SP)
        t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists() or t.is_symlink():
            t.unlink()
        t.symlink_to(so)
    subprocess.run([str(VENV / "bin/python"), "-I", "-m", "compileall", "-q", "-j", "8", str(out)], capture_output=True)
    return out


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def session(tag, stage, work, wls, seed):
    args, env_extra = parse(stage)
    ov = overlay(stage, work / tag / "overlay")
    port = free_port()
    tmp = work / tag / "t"; home = work / tag / "home"
    for d in (tmp, home):
        d.mkdir(parents=True, exist_ok=True)
    env = {"PATH": f"{VENV}/bin:/usr/local/cuda/bin:/usr/bin:/bin", "HOME": str(home), "TMPDIR": str(tmp),
           "PYTHONPATH": str(ov), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1",
           "VLLM_CACHE_ROOT": str(work / tag / "vllm"), "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")}
    if os.path.isdir("/.singularity.d/libs"):
        env["LD_LIBRARY_PATH"] = "/.singularity.d/libs"; env["TRITON_LIBCUDA_PATH"] = "/.singularity.d/libs"
    env.update(env_extra)
    cmd = [str(VENV / "bin/python"), "-P", "-m", "vllm.entrypoints.cli.main", "serve", MODEL, "--served-model-name",
           NAME, "--host", "127.0.0.1", "--port", str(port)] + LOCKED + args
    log = open(work / tag / "server.log", "w")
    pr = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, cwd=str(tmp))
    t0 = time.time(); res = {}
    try:
        while True:
            if pr.poll() is not None:
                sys.exit(f"[dev_bench] {tag} server exited; see {work / tag / 'server.log'}")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5); break
            except Exception:
                time.sleep(2)
            if time.time() - t0 > 1200:
                sys.exit("[dev_bench] server not ready in 20 min")
        print(f"[dev_bench] {tag}: ready in {time.time() - t0:.0f} s", flush=True)
        runs = [("warmup", 128, 16, 16, 16, seed + 7)] + [(f"{i}:{o}:{c}:{n}", i, o, c, n, seed + k) for k, (i, o, c, n) in enumerate(wls)]
        for name, i, o, c, n, sd in runs:
            rf = work / tag / f"res_{len(res)}.json"
            bc = [str(VENV / "bin/vllm"), "bench", "serve", "--backend", "vllm", "--model", NAME, "--tokenizer", MODEL,
                  "--base-url", f"http://127.0.0.1:{port}", "--endpoint", "/v1/completions", "--dataset-name", "random",
                  "--random-input-len", str(i), "--random-output-len", str(o), "--random-range-ratio", "0",
                  "--num-prompts", str(n), "--max-concurrency", str(c), "--request-rate", "inf", "--ignore-eos",
                  "--seed", str(sd), "--temperature", "1.0", "--top-p", "1.0", "--top-k", "0", "--disable-tqdm",
                  "--save-result", "--result-dir", str(rf.parent), "--result-filename", rf.name]
            benv = {"PATH": env["PATH"], "HOME": str(home), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "NO_PROXY": "127.0.0.1,localhost", "VLLM_NO_USAGE_STATS": "1"}
            subprocess.run(bc, env=benv, capture_output=True, text=True, cwd=str(tmp))
            if name == "warmup":
                continue
            try:
                d = json.loads(rf.read_text())
                res[name] = d.get("request_throughput")
                print(f"[dev_bench] {tag} {name}: {d.get('request_throughput'):.3f} req/s, completed {d.get('completed')}/{n}, "
                      f"median TTFT {d.get('median_ttft_ms', 0):.0f} ms, median TPOT {d.get('median_tpot_ms', 0):.1f} ms", flush=True)
            except Exception as e:
                res[name] = None
                print(f"[dev_bench] {tag} {name}: no result ({e})", flush=True)
    finally:
        try:
            os.killpg(pr.pid, 15); pr.wait(60)
        except Exception:
            try:
                os.killpg(pr.pid, 9)
            except Exception:
                pass
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wl", action="append", required=True, help="IN:OUT:CONC:N (input len, output len, concurrency, prompts)")
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    wls = [tuple(int(x) for x in w.split(":")) for w in a.wl]
    seed = a.seed if a.seed is not None else random.randrange(1 << 30)
    work = Path("/tmp/db") / time.strftime("%H%M%S")
    work.mkdir(parents=True, exist_ok=True)
    out = Path("/app/workspace/dev_runs"); out.mkdir(exist_ok=True)
    cand = session("cand", Path("/app/workspace"), work, wls, seed)
    summ = {"seed": seed, "candidate": cand}
    if a.paired:
        base = session("base", Path("/opt/srv/pristine"), work, wls, seed)
        summ["baseline"] = base
        summ["ratio"] = {k: (cand[k] / base[k] if cand.get(k) and base.get(k) else None) for k in cand}
        for k, v in summ["ratio"].items():
            print(f"[dev_bench] ratio {k}: {v if v is None else round(v, 4)}")
    (out / f"{work.name}.json").write_text(json.dumps(summ, indent=1))
    shutil.copy(work / "cand" / "server.log", out / f"{work.name}_cand_server.log")
    print(f"[dev_bench] summary: {out / (work.name + '.json')}")


if __name__ == "__main__":
    main()
