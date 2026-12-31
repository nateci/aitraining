"""Closed-loop load test against a running server.

At concurrency C, C clients each send a request, wait for it to finish, and send
the next. The workload is seeded, so every run sends the same requests: random
prompts (no shared prefixes) and output lengths of 32-128 tokens, ignoring EOS.
With --shared-words N, every request also starts with the same N-word system prompt.
    TTFT  request sent -> first text received, including time queued
    TPOT  average gap between tokens after the first, for one request
    stall longest gap between two chunks, for one request
"""
import argparse
import asyncio
import json
import random
import time

import httpx
import numpy as np

from bench.gpu_guard import wait_until_cool

WORDS = ("river engine cloud paper signal garden market window copper planet story bridge "
         "winter camera forest number letter music silver road ocean table light stone").split()


def workload(n: int, seed: int, shared_words: int = 0) -> list[dict]:
    rng = random.Random(seed)
    system = []
    if shared_words:
        text = " ".join(random.Random(f"system {seed}").choices(WORDS, k=shared_words))
        system = [{"role": "system", "content": text}]
    return [{
        "messages": system + [{"role": "user", "content": " ".join(rng.choices(WORDS, k=rng.randint(20, 500)))}],
        "max_tokens": rng.randint(32, 128), "temperature": 0, "ignore_eos": True, "stream": True,
    } for _ in range(n)]


async def send(client: httpx.AsyncClient, body: dict) -> dict:
    start = time.perf_counter()
    arrivals, text, usage = [], "", None
    async with client.stream("POST", "/v1/chat/completions", json=body) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: {"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"]["message"])
            if event["choices"] and event["choices"][0]["delta"].get("content"):
                arrivals.append(time.perf_counter())
                text += event["choices"][0]["delta"]["content"]
            usage = event.get("usage") or usage
    assert usage["completion_tokens"] == body["max_tokens"]
    return {
        "text_start": text[:60],  # to check that systems agree
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
        "output_tokens": usage["completion_tokens"],
        "ttft_s": arrivals[0] - start,
        "tpot_s": (arrivals[-1] - arrivals[0]) / (usage["completion_tokens"] - 1),
        "stall_s": float(np.diff(arrivals).max()),
        "latency_s": time.perf_counter() - start,
    }


async def run_level(url: str, bodies: list[dict], concurrency: int) -> dict:
    pending = iter(enumerate(bodies))
    results = []

    async def client_loop(client):
        for i, body in pending:
            results.append({"id": i, **await send(client, body)})

    limits = httpx.Limits(max_connections=concurrency)
    async with httpx.AsyncClient(base_url=url, timeout=600, limits=limits) as client:
        start, cpu = time.perf_counter(), time.process_time()
        await asyncio.gather(*(client_loop(client) for _ in range(concurrency)))
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu
    # Near 1.0, this single-threaded client is the bottleneck, not the server.
    return {"concurrency": concurrency, "elapsed_s": elapsed, "client_cpu": cpu / elapsed, "requests": results,
            "output_tok_s": sum(r["output_tokens"] for r in results) / elapsed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--shared-words", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--extra", type=json.loads, default={}, help="JSON fields to add to every request")
    ap.add_argument("--cool-to", type=int, default=70, help="GPU temperature to wait for before each level")
    ap.add_argument("--out", help="write results as JSON")
    args = ap.parse_args()

    def requests(*a):
        return [body | args.extra for body in workload(*a)]

    asyncio.run(run_level(args.url, requests(4, 999), 2))  # warm up
    levels = []
    print(f"{'conc':>4} {'reqs':>5} {'out tok/s':>10} {'TTFT p50/p95 ms':>17} "
          f"{'TPOT p50/p95 ms':>16} {'stall p95 ms':>13} {'latency p50/p95 s':>18} {'cached':>7}")
    for c in args.concurrency:
        wait_until_cool(args.cool_to)  # start every level from a similar temperature
        # At least 3 rounds per client, so filling and draining do not dominate.
        # Each level gets its own prompts, or it would find the last level's in the cache.
        level = asyncio.run(run_level(args.url, requests(max(24, 3 * c), args.seed * 1000 + c, args.shared_words), c))
        levels.append(level)

        prompt, hit = (sum(r[k] for r in level["requests"]) for k in ("prompt_tokens", "cached_tokens"))
        cached = hit / prompt

        def pct(key, scale=1e3, digits=0):
            p50, p95 = np.percentile([r[key] for r in level["requests"]], [50, 95]) * scale
            return f"{p50:.{digits}f}/{p95:.{digits}f}"
        print(f"{c:>4} {len(level['requests']):>5} {level['output_tok_s']:>10.1f} {pct('ttft_s'):>17} "
              f"{pct('tpot_s', digits=1):>16} {pct('stall_s').split('/')[1]:>13} {pct('latency_s', 1, 1):>18} {cached:>7.0%} (client CPU {level['client_cpu']:.0%})",
              flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"seed": args.seed, "shared_words": args.shared_words, "levels": levels}, f, indent=1)


if __name__ == "__main__":
    main()
