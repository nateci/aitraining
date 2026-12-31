# Benchmark report

How this engine compares with Hugging Face Transformers and vLLM, serving
Qwen2.5-0.5B-Instruct on a laptop RTX 4070 (8 GB). Measured 30-31 December 2026. All "this
engine" figures are for the current version; the last section shows what changed.

## Summary

- **Against Hugging Face, one request at a time:** 13x the throughput with 16 clients
  (575 against 44 tokens/s), and 1.6x with a single client (71 against 44).
- **Against Hugging Face with static batching:** 1.8x the throughput with 16 clients
  (575 against 327), and the median first token arrives in 44 ms instead of 1 second.
- **Against vLLM:** vLLM is 2.4 to 2.7x faster at every load tested. Use vLLM in
  production; this engine is a small, readable implementation of the same main ideas.

## Results

Output tokens per second, all requests together. Each value is the median of three
rounds, with the lowest and highest in brackets.

| Clients | HF, one at a time | HF, static batching | This engine | vLLM |
|---:|---:|---:|---:|---:|
| 1 | 44 (44-47) | same as one at a time | 71 (66-74) | 189 (189-189) |
| 16 | 44 (43-44) | 327 (276-336) | 575 (559-577) | 1,518 (1,460-1,728) |
| 64 | not run | stopped by heat limit | 1,394 (1,339-1,402) | 3,452 (3,385-3,643) |
| 16, shared 2,000-word prompt | not run | stopped by heat limit | 547 (517-560) | 1,309 (1,273-1,391) |

Latency, over the requests of all three rounds:

| Clients | System | First token p50 / p95 (ms) | Time per token p50 (ms) | Whole request p50 / p95 (s) |
|---:|---|---:|---:|---:|
| 1 | HF, one at a time | 28 / 45 | 21.9 | 1.9 / 2.7 |
| | this engine | 21 / 37 | 14.0 | 1.2 / 1.8 |
| | vLLM | 21 / 28 | 4.9 | 0.4 / 0.6 |
| 16 | HF, one at a time | 23,584 / 29,847 | 22.6 | 25.2 / 31.6 |
| | HF, static batching | 1,005 / 2,731 | 27.3 | 3.5 / 5.1 |
| | this engine | 44 / 781 | 20.7 | 1.6 / 2.9 |
| | vLLM | 36 / 563 | 6.4 | 0.6 / 1.2 |
| 64 | this engine | 171 / 2,265 | 35.2 | 3.0 / 5.8 |
| | vLLM | 88 / 931 | 13.7 | 1.2 / 2.4 |
| 16, shared prompt | this engine | 60 / 886 | 21.5 | 1.7 / 3.1 |
| | vLLM | 54 / 563 | 8.0 | 0.7 / 1.4 |

With the shared prompt, both this engine and vLLM served 86% of prompt tokens from cache.

## What the numbers say

**Continuous batching improves waiting more than throughput.** Static batching already
gets most of the throughput, because it also runs many requests per step. But a new
request must wait for the whole current batch to finish. Here it joins within a few steps.

**The gap to vLLM is present with a single client,** where batching and scheduling
play no part: 14 ms per token against 5 ms. The time is therefore mostly in running one
model step, as many small GPU operations. The last section covers this.

**The slowest first tokens come from bursts.** Every run starts with all clients at
once, and this engine admits one prompt per step, so the last of 64 waits over 2 seconds.

## Method

- **Workload:** each client sends a request, waits for the full reply, then sends the
  next. Prompts are 20-500 random words, replies are exactly 32-128 tokens, decoding is
  greedy. There are 24, 48 and 192 requests at 1, 16 and 64 clients. All systems get the
  same requests; each round uses new ones.
- **Isolation:** each server runs alone in a Linux container and is reached over HTTP from
  the Windows host. Server order rotates each round. Each level is preceded by a pause for the
  GPU to cool to 69 C, for up to 90 seconds.
- **Settings:** all use bf16, and all but the one-at-a-time server run at most 64
  requests at once. This engine and vLLM get the same cache memory (65,536 tokens) and
  the same 4,096-token context limit, with prefix caching on, its default in both.
- **Hugging Face:** `generate()` behind a small server written for this test
  (`bench/hf_server.py`). In batched mode it is patched to use a faster attention kernel
  than it would pick by default.
- **Versions:** RTX 4070 Laptop, driver 621.47, Windows 11, Docker 29.2.1. This engine and
  Hugging Face: PyTorch 2.5.1+cu121, Transformers 4.57.6. vLLM 0.36.0: PyTorch 2.14.0+cu132.

**Do the systems produce the same text?** Mostly. With 16 clients, the first 60 characters
matched Hugging Face one at a time in 108 of 144 replies for this engine, 107 for static
batching and 111 for vLLM. Differences are expected, because bf16 rounding changes with
batch size and can flip close choices. This engine's tests check exact
agreement with Hugging Face in float32.

## Limits

- This engine's current version was measured a day after the other systems. The previous
  version was rerun alongside it and came within 3% of its earlier result at every load.
- One laptop, one 0.5B model, one kind of synthetic workload. The 1.5B model has not been tested.
- **Heat:** a watchdog stops any run at 82 C. Hugging Face with static batching reached
  that at 32 clients (one attempt), 64 clients (two attempts) and with the shared prompt
  (three attempts), so those have no result. That is not evidence about its speed there.
- **Clock speed:** the GPU sometimes dropped below its usual 2,415 MHz under load. This was not
  corrected for.
- Hugging Face's own continuous batching was not tested.
- The load generator used up to about half of one CPU core at vLLM's highest rate, so
  vLLM's 64-client figure may be slightly low.
- The versions of PyTorch differ, so part of the gap to vLLM may come from that.

## What made a step faster

A profile showed that one decode step launched over 1,000 GPU operations, and that the
step took almost as long for 1 request as for 64. Overhead per operation was costing
more than the arithmetic. Three changes in `engine/model.py` roughly halved the count:

- RMSNorm runs as PyTorch's single-kernel LayerNorm on each vector paired with its negative
- the query, key and value projections are one matrix product
- queries and keys are rotated together, with the minus sign stored in the lookup table

One decode step with about 300 tokens of context, two runs each in the order before, after,
after, before (`bench/profile_step.py`):

| Requests | Step before (ms) | Step after (ms) | GPU time before (ms) | GPU time after (ms) | GPU operations |
|---:|---:|---:|---:|---:|---:|
| 1 | 20.5, 21.8 | 14.5, 14.9 | 14.7, 18.3 | 10.4, 10.2 | 1,052 to 542 |
| 16 | 26.8, 32.7 | 17.2, 19.4 | 17.2, 17.3 | 12.4, 12.1 | 1,221 to 711 |
| 64 | 27.6, 32.1 | 18.3, 20.2 | 24.4, 21.8 | 17.1, 17.3 | 1,269 to 711 |

Over HTTP, median output tokens per second of three alternating rounds:

| Clients | Before | After | Change |
|---:|---:|---:|---:|
| 1 | 48 | 71 | +47% |
| 16 | 424 | 575 | +36% |
| 64 | 1,087 | 1,394 | +28% |
| 16, shared 2,000-word prompt | 402 | 547 | +36% |

## Reproduce

Needs Docker with GPU access and about 32 GB of disk for the two images.

```
docker compose up --build --wait   # builds the image and downloads the model
docker compose down
python -m bench.compare run --round 0      # then --round 1 and --round 2
python -m bench.compare report
```

`bench.progress` shows a live page while it runs. Raw data for every request is in
`bench/results/compare/` for the other systems and the previous version of this engine, and
`bench/results/fewer_ops/` for the before and after runs. Results from earlier stages, measured under different
conditions, are in the [README](README.md).
