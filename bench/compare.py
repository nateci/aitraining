"""Compare this engine with Hugging Face and vLLM, each in a Linux container on the same GPU.

    docker compose build
    python -m bench.compare run --round 0      (then 1 and 2)
    python -m bench.compare report

Only one server runs at a time, and the order rotates each round so that no system
always gets the coolest GPU. A round uses the same requests for every system. The
container is killed if the GPU gets too hot. Needs the ai_models volume, which
`docker compose up` fills with the model.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

import numpy as np

from bench.gpu_guard import kill_tree, temperature, wait_until_cool

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
VLLM = "vllm/vllm-openai:v0.36.0-x86_64"
PORT = 8018
NAME = "engine-bench"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "results", "compare")

HF = ["--entrypoint", "python", "inference-engine", "-m", "bench.hf_server", "--host", "0.0.0.0"]
# All servers: bf16, at most 64 requests at once. The engine and vLLM also get the same
# cache memory (65,536 tokens) and context limit. vLLM would otherwise apply the
# model's default repetition penalty, which the others do not.
SYSTEMS = {
    "hf-serial": HF + ["--max-batch", "1"],
    "hf-batch": HF + ["--max-batch", "64"],
    "engine": ["inference-engine"],
    "vllm": [VLLM, "--model", MODEL, "--dtype", "bfloat16", "--max-model-len", "4096",
             "--max-num-seqs", "64", "--gpu-memory-utilization", "0.7", "--kv-cache-memory-bytes", str(65536 * 12288),
             "--generation-config", "vllm", "--enable-prompt-tokens-details"],
}
# workload -> (load test options, systems). One at a time, more clients only means a
# longer queue, so hf-serial skips 64; with one client, hf-batch is the same as hf-serial.
# hf-batch is limited to 16 clients and short prompts: at 32 and 64 clients, and with the
# shared prompt, it reached the 82 C limit on the test laptop every time.
WORKLOADS = {
    "random": (["--shared-words", "0"], {"hf-serial": [1, 16], "hf-batch": [16],
                                         "engine": [1, 16, 64], "vllm": [1, 16, 64]}),
    "shared": (["--shared-words", "2000"], {"engine": [16], "vllm": [16]}),
}


def docker(*args, check=True) -> str:
    out = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and out.returncode:
        raise RuntimeError(out.stderr.strip())
    return out.stdout + out.stderr


def start(system: str) -> float:
    docker("run", "-d", "--name", NAME, "--gpus", "all", "--shm-size", "2g",
           "-p", f"127.0.0.1:{PORT}:8000", "-v", "ai_models:/models:ro", "-v", f"{ROOT}/bench:/app/bench:ro",
           "-e", "HF_HOME=/models", "-e", "HF_HUB_OFFLINE=1", *SYSTEMS[system])
    began = time.monotonic()
    while time.monotonic() - began < 420:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3)
            return time.monotonic() - began
        except OSError:
            pass
        if docker("inspect", "-f", "{{.State.Running}}", NAME).strip() != "true":
            break
        time.sleep(1)
    raise RuntimeError(f"{system} did not start:\n" + docker("logs", "--tail", "60", NAME))


def load(system: str, workload: str, round_: int, max_temp: int) -> None:
    options, levels = WORKLOADS[workload]
    out = os.path.join(OUT, f"{workload}_{system}_{round_}.json")
    command = [sys.executable, "-m", "bench.load", "--url", f"http://127.0.0.1:{PORT}", "--seed", str(round_),
               "--cool-to", "69", "--concurrency", *map(str, levels[system]), "--out", out, *options]
    if system == "vllm":  # it leaves token counts out of a stream unless asked
        command += ["--extra", '{"stream_options": {"include_usage": true}}']
    proc = subprocess.Popen(command, cwd=ROOT, start_new_session=os.name != "nt")
    peak = 0
    try:
        while proc.poll() is None:
            peak = max(peak, temperature())
            if peak >= max_temp:
                docker("kill", NAME)
                raise RuntimeError(f"GPU at {peak:.0f} C, stopped")
            time.sleep(1)
    finally:
        if proc.poll() is None:
            kill_tree(proc)
    if proc.returncode:
        raise RuntimeError("load test failed:\n" + docker("logs", "--tail", "40", NAME))
    print(f"      peak {peak:.0f} C", flush=True)


def run(args) -> None:
    SYSTEMS["engine"] = [args.image]
    os.makedirs(OUT, exist_ok=True)
    names = args.systems or list(SYSTEMS)
    shift = args.round % len(names)
    failed = []
    for system in names[shift:] + names[:shift]:
        wait_until_cool(69, timeout=180)
        try:
            print(f"== round {args.round}: {system}, ready in {start(system):.0f} s", flush=True)
            for workload, (_, levels) in WORKLOADS.items():
                if system in levels:
                    load(system, workload, args.round, args.max_temp)
        except RuntimeError as e:
            failed.append(system)
            print(f"{system} FAILED: {e}", flush=True)
        finally:
            docker("rm", "-f", NAME, check=False)
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


def report(args) -> None:
    for workload, (_, systems) in WORKLOADS.items():
        print(f"\n{workload}\n\n| Clients | System | Output tok/s | min-max | TTFT p50 / p95 (ms) | "
              "Time per token p50 (ms) | Latency p50 / p95 (s) | Cached |\n|---:|---|---:|---:|---:|---:|---:|---:|")
        for clients in sorted({c for levels in systems.values() for c in levels}):
            for system in SYSTEMS:
                if clients not in systems.get(system, []):
                    continue
                rates, requests = [], []
                for r in range(args.rounds):
                    with open(os.path.join(OUT, f"{workload}_{system}_{r}.json")) as f:
                        level = next(l for l in json.load(f)["levels"] if l["concurrency"] == clients)
                    rates.append(level["output_tok_s"])
                    requests += level["requests"]

                def pct(key, scale, digits=0):
                    p = np.percentile([r[key] for r in requests], [50, 95]) * scale
                    return f"{p[0]:,.{digits}f} / {p[1]:,.{digits}f}"
                cached = sum(r["cached_tokens"] for r in requests) / sum(r["prompt_tokens"] for r in requests)
                print(f"| {clients} | {system} | {np.median(rates):,.0f} | {min(rates):,.0f}-{max(rates):,.0f} | "
                      f"{pct('ttft_s', 1e3)} | {pct('tpot_s', 1e3, 1).split(' / ')[0]} | "
                      f"{pct('latency_s', 1, 1)} | {cached:.0%} |")


    # Greedy requests should produce the same text everywhere, apart from bf16 rounding.
    def texts(system):
        found = {}
        for r in range(args.rounds):
            with open(os.path.join(OUT, f"random_{system}_{r}.json")) as f:
                for level in json.load(f)["levels"]:
                    if level["concurrency"] == 16:
                        found |= {(r, q["id"]): q["text_start"] for q in level["requests"]}
        return found
    reference = texts("hf-serial")
    print("\nReplies whose first 60 characters match hf-serial, 16 clients:")
    for system in SYSTEMS:
        same = sum(reference[k] == v for k, v in texts(system).items())
        print(f"  {system}: {same} of {len(reference)}")


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=OUT, help="where the results are kept")
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--round", type=int, default=0)
    p.add_argument("--systems", nargs="+", choices=SYSTEMS)
    p.add_argument("--max-temp", type=int, default=82)
    p.add_argument("--image", default="inference-engine", help="engine image, to compare two versions")
    p.set_defaults(fn=run)
    p = sub.add_parser("report")
    p.add_argument("--rounds", type=int, default=3)
    p.set_defaults(fn=report)
    args = ap.parse_args()
    OUT = os.path.abspath(args.dir)
    args.fn(args)


if __name__ == "__main__":
    main()
