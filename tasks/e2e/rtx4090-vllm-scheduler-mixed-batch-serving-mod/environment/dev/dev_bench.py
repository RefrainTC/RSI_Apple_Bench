#!/usr/bin/env python3
"""Concurrent-burst dev benchmark (added in the RTX 4090 variant; upstream ships only /app/run_dev_bench.py).

    bash /app/dev_bench.sh --burst 128 --max-tokens 128 [--long 0.25 --medium 0.25] [--rounds 5] [--no-server --port P]

Launches /app/submission/launch_server.sh (PORT, MODEL_PATH as the verifier passes them), sends `--burst` concurrent
chat requests per round (greedy, `--max-tokens` each), built from PUBLIC filler texts in the given short / long /
medium proportions, and prints the median burst makespan over the rounds. The load is yours to choose; the scored
workloads, their prompts and the baseline are not shown here, and a good dev number does not guarantee the score.
"""
import argparse, json, os, signal, statistics, subprocess, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

FILLER = ("Rivers shape the land they cross: they carve valleys, carry sediment to the sea and build deltas where "
          "they slow down. Over centuries a meandering river shifts its bed, leaving oxbow lakes behind. ")
SHORT = "Give one practical tip for keeping a vegetable garden healthy."
MEDIUM = "Summarise the passage below in three sentences.\n\n" + FILLER * 6
LONG = "Read the notes below and list the main ideas.\n\n" + FILLER * 45


def send(port, content, mt):
    body = json.dumps({"model": "default", "messages": [{"role": "user", "content": content}],
                       "max_tokens": mt, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["usage"]["completion_tokens"]


def wait(port, proc, timeout=1800):
    t = time.time()
    while time.time() - t < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("server exited early")
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=4); return
        except Exception:
            time.sleep(3)
    raise TimeoutError("server never became ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--burst", type=int, required=True); ap.add_argument("--max-tokens", type=int, required=True)
    ap.add_argument("--long", type=float, default=0.0); ap.add_argument("--medium", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--port", type=int, default=30101)
    ap.add_argument("--no-server", action="store_true")
    a = ap.parse_args()
    nl, nm = int(a.burst * a.long), int(a.burst * a.medium)
    msgs = [LONG] * nl + [MEDIUM] * nm + [SHORT] * (a.burst - nl - nm)
    proc = None
    try:
        if not a.no_server:
            env = {**os.environ, "PORT": str(a.port), "MODEL_PATH": "/app/model"}
            proc = subprocess.Popen(["bash", "/app/submission/launch_server.sh"], env=env, preexec_fn=os.setsid)
            wait(a.port, proc)
        for _ in range(3):
            send(a.port, SHORT, 16)
        spans = []
        for _ in range(a.rounds):
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=a.burst) as ex:
                toks = list(ex.map(lambda m: send(a.port, m, a.max_tokens), msgs))
            spans.append((time.perf_counter() - t) * 1000)
        print(f"burst {a.burst} (long {nl}, medium {nm}, short {a.burst - nl - nm}) x {a.max_tokens} tokens: "
              f"median makespan {statistics.median(spans):.1f} ms over {a.rounds} rounds "
              f"(min {min(spans):.1f}, max {max(spans):.1f}); last round generated {sum(toks)} tokens")
    finally:
        if proc is not None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                pass


if __name__ == "__main__":
    main()
