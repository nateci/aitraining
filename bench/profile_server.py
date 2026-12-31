"""Where the server's GPU worker spends its time under load.

    python -m bench.profile_server [--concurrency 64]

Runs the real server in this process and bench.load in another, and times each part
of the worker loop. Counting starts once more than 2 requests are in flight, which
leaves out the load test's warm-up.
"""
import argparse
import subprocess
import sys
import threading
import time

import numpy as np
import uvicorn

from engine import engine as engine_module
from engine import server
from engine.engine import DEFAULT_MODEL, Engine

PARTS = {"_receive": "receive", "_admit": "admit (prefill)", "_step": "decode step", "_publish": "publish"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--port", type=int, default=8021)
    args = ap.parse_args()

    loops = []  # one dict per pass of the worker loop
    current = {}

    def timed(owner, name, label):
        real = getattr(owner, name)

        def wrapper(*a):
            began = time.perf_counter()
            try:
                return real(*a)
            finally:
                current[label] = current.get(label, 0) + time.perf_counter() - began
        setattr(owner, name, wrapper)
    for name, label in PARTS.items():
        timed(server.Worker, name, label)
    timed(engine_module, "sample", "wait for GPU")
    timed(engine_module.Engine, "start", "prefill")

    real_loop = server.Worker._loop_once

    def loop_once(self):
        current.clear()
        began, cpu = time.perf_counter(), time.thread_time()
        real_loop(self)
        ended = time.perf_counter()
        loops.append({**current, "total": ended - began, "cpu": time.thread_time() - cpu, "end": ended,
                      "running": len(self.engine.running), "in flight": len(self.jobs)})
    server.Worker._loop_once = loop_once

    app = server.create_app(Engine(args.model))
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=args.port, log_level="warning"))
    web_cpu = []  # (time, CPU seconds used by the web server's thread)

    @app.middleware("http")
    async def sample_cpu(request, call_next):
        web_cpu.append((time.perf_counter(), time.thread_time()))
        return await call_next(request)

    status = []

    def client():
        while not web.started:
            time.sleep(0.1)
        status.append(subprocess.run(
            [sys.executable, "-m", "bench.load", "--url", f"http://127.0.0.1:{args.port}",
             "--concurrency", str(args.concurrency)]).returncode)
        web.should_exit = True
    threading.Thread(target=client).start()
    web.run()
    if status != [0]:
        sys.exit("the load test failed")

    first = next(i for i, r in enumerate(loops) if r["in flight"] > 2)
    loops = loops[first:]
    span = sum(r["total"] for r in loops)
    print(f"\n{len(loops)} loops, {span:.1f} s, median {np.median([r['running'] for r in loops]):.0f} running")
    for label in PARTS.values():
        spent = sum(r.get(label, 0) for r in loops)
        print(f"  {label:<16} {spent:6.2f} s  {spent / span:4.0%}")
    inside = [s for s in web_cpu if s[0] >= loops[0]["end"]]
    print(f"web thread CPU: {(inside[-1][1] - inside[0][1]) / (inside[-1][0] - inside[0][0]):.0%} of the time, "
          f"worker thread CPU: {sum(r['cpu'] for r in loops) / span:.0%}")
    for name, group in (("without a new prompt", [r for r in loops if "prefill" not in r]),
                        ("with a new prompt", [r for r in loops if "prefill" in r])):
        group = [r for r in group if r["running"] >= args.concurrency / 2]
        if group:
            med = {k: np.median([r.get(k, 0) for r in group]) * 1e3
                   for k in ("total", "prefill", "decode step", "wait for GPU", "publish")}
            print(f"{len(group):>4} loops {name:<21}" + ", ".join(f"{k} {v:.1f}" for k, v in med.items()) + " ms")


if __name__ == "__main__":
    main()
