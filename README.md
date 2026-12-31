# Small LLM inference engine

A from-scratch inference engine for Qwen2.5 in PyTorch, built to run on an 8 GB
laptop RTX 4070. Tested with the 0.5B model; 1.5B has the same architecture but is untested. The transformer, KV cache, sampling and serving
loop are written here; Hugging Face is used at runtime only for the tokenizer
and weight download, and in tests as the reference to match.

## Status

- [x] **Stage 1: correct engine.** KV-cached decoding, sampling, streaming HTTP API
- [x] **Stage 2: optimizations.** Continuous batching, memory-aware scheduling, prefix reuse
- [x] **Stage 3: benchmarks and deployment.** Load tests, metrics, Docker, comparison report

## Results

Output tokens per second on the same GPU, each system in its own Linux container:

| Clients | Hugging Face, one at a time | Hugging Face, static batching | This engine | vLLM |
|---:|---:|---:|---:|---:|
| 1 | 44 | same | 71 | 189 |
| 16 | 44 | 327 | 575 | 1,518 |
| 64 | not run | not completed | 1,394 | 3,452 |

vLLM is about 2.5x faster. The [benchmark report](BENCHMARKS.md) has latency, method and
limits. The Stage 1 and 2 sections below are older measurements of each change on its own.

## Run it with Docker

Needs an NVIDIA GPU, and on Windows Docker Desktop with WSL 2.

```
docker compose up --wait
```

This builds the image (about 5.5 GB, mostly PyTorch and CUDA), downloads the model
into a volume on first start, and returns once the server is healthy on
`http://127.0.0.1:8000`. Server options go under `command` in `compose.yaml`.

## Run it with Python

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m engine.server
```

This needs Python 3.12. The first run downloads about 1 GB of weights. For the larger, untested model, add
`--model Qwen/Qwen2.5-1.5B-Instruct`.

```
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"What is a KV cache?\"}]}"
```

The endpoint is a subset of OpenAI's chat completions: `messages`, `stream`,
`max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, plus `ignore_eos` for
benchmarks. Unsupported options are rejected with a 422. Responses include
`timings` (queue time, time to first token, total). `GET /health` reports
how many requests are running and queued, cache use, and preemptions. There is no authentication, so it listens on localhost only
by default.

## Metrics

`GET /metrics` serves Prometheus metrics:

| Metric | Meaning |
|---|---|
| `engine_requests_total{outcome}` | Finished requests: `stop`, `length`, `cancelled`, `error` |
| `engine_output_tokens_total`, `engine_prompt_tokens_total` | Tokens generated and received; use `rate()` for throughput |
| `engine_cached_prompt_tokens_total` | Prompt tokens served from the prefix cache |
| `engine_queue_seconds`, `engine_ttft_seconds`, `engine_time_per_output_token_seconds`, `engine_request_seconds` | Latency histograms |
| `engine_running_requests`, `engine_queued_requests` | Current load |
| `engine_kv_blocks_total`, `engine_kv_blocks_used`, `engine_kv_blocks_idle` | Cache memory |
| `engine_preemptions_total` | Requests paused because the cache was full |

## How it works

| File | Contents |
|---|---|
| `engine/model.py` | Transformer, rotary embeddings, block-based KV cache, weight loading |
| `engine/sampling.py` | Greedy, temperature, top-k, top-p |
| `engine/engine.py` | Continuous batching, scheduling, streaming detokenizer |
| `engine/server.py` | HTTP API and the worker thread that owns the GPU |
| `engine/metrics.py` | Prometheus metrics |

**Batching.** Up to `--max-batch` requests (default 64) generate together. Each
pass of the worker loop admits at most one waiting request, by prefilling its
prompt, then decodes one token for every running request. Requests of different
lengths share a batch through an attention mask.

**Memory.** The KV cache is one pool of 32-token blocks, `--kv-tokens` in total
(default 65,536, or 0.8 GB for the 0.5B model). A request takes a block only when
it needs one, so memory follows actual length, not the longest possible request.

- *Admission:* the first request in line starts when its prompt fits with one spare
  block left for each running request. Nobody skips the queue.
- *Preemption:* if the pool still runs out, the newest request gives up its blocks
  and returns to the front of the queue. Its cache is recomputed later and its
  random stream is kept, so its output does not change. The oldest request always
  advances, so the engine cannot stall.

**Prefix reuse.** Requests that start with the same tokens, such as a shared system
prompt or the earlier turns of a chat, share cache blocks and skip that part of
the prefill. Each full block is published under a hash of its tokens and all
tokens before it. Finished requests leave their blocks behind, and the least
recently used are evicted when space is needed. Responses report the hits as
`usage.prompt_tokens_details.cached_tokens`; `--no-prefix-cache` turns it off.
The cache is shared by all clients, and a faster first token can reveal that
someone else sent the same prefix, so turn it off if clients do not trust each other.

PyTorch's attention needs contiguous rows, so each step gathers the blocks of all
running requests. Decode steps avoid the further copy that grouped-query attention
usually costs by letting query heads share one key/value head directly.

## Tests

```
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

These compare logits and 100-token greedy output with Hugging Face in float32,
check cached decoding against a full forward pass, and exercise the HTTP API.
Batched, preempted and prefix-sharing requests with mixed lengths and sampling settings must
produce exactly what each produces alone. That guarantee is tested in float32; in bf16, which the
server uses, rounding can occasionally change a near-tied choice.

To protect a laptop GPU, run long jobs under the watchdog. It waits for the GPU to
cool first, and kills the job at 82 C:

```
.venv\Scripts\python -m bench.gpu_guard -- .venv\Scripts\python -m pytest
```

## Stage 2: prefix reuse

HTTP load test with the same code, reuse off and on. Runs were made in the order off,
on, on, off, each from a cooled GPU; pairs show both runs.

| Workload | Clients | Reuse | Output tok/s | TTFT p50 (ms) | Longest stall p95 (ms) | Prompt tokens cached |
|---|---:|---|---:|---:|---:|---:|
| Same 2,000-word system prompt | 1 | off | 41 | 95 | 51 | 0% |
| | | on | 39 | **40** | 75 | 84% |
| Same 2,000-word system prompt | 16 | off | 283, 292 | 209, 182 | 133, 133 | 0% |
| | | on | **378, 387** | **87, 91** | 78, 73 | 85% |
| Unrelated prompts | 16 | off | 395, 413 | 74, 72 | 94, 92 | 0% |
| | | on | 384, 352 | 78, 77 | 106, 108 | 0% |

With 16 clients sharing a long prompt, throughput rises about 33% and the first token
arrives in under half the time. Running requests also stall less, because each new
arrival needs a much shorter prefill.

On unrelated prompts reuse measured about 9% slower. The cause is not known: timed in
isolation, decode steps differ by about 1% and hashing a prompt takes 0.03 ms.

These runs use driver 621.47 and cooler starts than the sections below, so compare
within a table, not between tables.

## Stage 2: memory-aware scheduling

Same load test as the next section. "Fixed rows" is the previous version, which
reserves the maximum length for every slot. Both versions get the same amount of
cache memory. The first two groups were run twice, in opposite order, and show both
runs; the rest are single runs.

| Cache (tokens) | Clients | Version | Output tok/s | TTFT p50 (s) | Latency p50 (s) |
|---:|---:|---|---:|---:|---:|
| 65,536 | 16 | fixed rows (16 slots of 4096) | 346, 330 | 0.08, 0.07 | 3.0, 3.1 |
| | | blocks | 322, 353 | 0.07, 0.07 | 3.2, 2.9 |
| 65,536 | 64 | fixed rows (16 slots of 4096) | 404, 359 | 8.8, 10.0 | 11.3, 12.7 |
| | | blocks | **782, 844** | 0.3, 0.3 | 5.6, 5.2 |
| 8,192 | 16 | fixed rows (4 slots of 2048) | 104 | 8.3 | 10.9 |
| | | blocks | **311** | 0.08 | 3.4 |
| 8,192 | 64 | blocks | 467 | 6.7 | 9.5 |

At 16 clients both versions fit everyone, and the difference is noise. The gain
comes from fitting more requests in the same memory, so it depends on requests being
shorter than the maximum length. With 64 running, each request streams more slowly:
about 60 ms per token instead of 40 ms.

None of these runs needed a preemption. That path is covered by the tests and by a
separate server check with short prompts and long outputs; its cost under load has
not been measured.

## Stage 2: continuous batching

Load test over HTTP with C clients, each sending its next request when the last
one finishes. Prompts are 20-500 random words, outputs 32-128 tokens, and both
servers get the same requests. Same hardware and model as the Stage 1 baseline.

| Clients | Server | Output tok/s | TTFT p50 / p95 (s) | Time per token p50 (ms) | Latency p50 (s) |
|---:|---|---:|---:|---:|---:|
| 1 | one at a time | 44.1 | 0.03 / 0.04 | 21 | 1.9 |
| | batching | 38.0 | 0.03 / 0.04 | 26 | 2.1 |
| 4 | one at a time | 45.5 | 5.30 / 6.60 | 22 | 6.9 |
| | batching | 101.2 | 0.07 / 0.17 | 36 | 3.0 |
| 16 | one at a time | 38.2 | 29.2 / 34.9 | 26 | 31.3 |
| | batching | **331.1** | 0.08 / 0.83 | 38 | 3.0 |

At 16 clients batching gives 8.7x the throughput. The cost is that each request
streams more slowly: about 38 ms per token instead of 26 ms.

Each level is one run of 24-48 requests, so p95 values are rough. Speeds on this
laptop also drift by 20% or more as it heats up. The single-client difference is
within that: alternating the two versions three times gave overlapping ranges
(26-40 tok/s before, 25-37 after). Reproduce with `python -m bench.load` against
a running server.

## Stage 1 baseline

One request at a time, Qwen2.5-0.5B-Instruct, bf16, greedy, 64 output tokens,
median of 5 runs. RTX 4070 Laptop (8 GB), Windows 11, PyTorch 2.5.1+cu121,
Transformers 4.57.6.

| Prompt tokens | System | Prefill (ms) | Decode (tok/s) |
|---:|---|---:|---:|
| 32 | this engine | 22.2 | 53.2 |
| | HF, fused attention | 25.0 | 44.4 |
| | HF, as installed | 31.6 | 37.3 |
| 512 | this engine | 22.3 | 50.8 |
| | HF, fused attention | 25.3 | 42.5 |
| | HF, as installed | 35.1 | 35.6 |
| 2048 | this engine | 81.2 | 46.8 |
| | HF, fused attention | 71.5 | 37.7 |
| | HF, as installed | 386.3 | 33.4 |

**Compare against "HF, fused attention".** On Windows, PyTorch has no flash
attention, and its other fast kernel rejects the grouped-query layout that
Transformers passes in, so Hugging Face as installed falls back to a much slower
kernel. That is a platform quirk, not an advantage of this engine. The fused rows
work around it (see `bench/baseline.py`).

These are small-sample numbers from a laptop that was also driving a display.
The [benchmark report](BENCHMARKS.md) has the proper load tests. Reproduce with
`python -m bench.baseline`; raw data is in `bench/results/`.
