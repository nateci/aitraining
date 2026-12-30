# Small LLM inference engine

A from-scratch inference engine for Qwen2.5 (0.5B and 1.5B) in PyTorch, built to
run on an 8 GB laptop RTX 4070. The transformer, KV cache, sampling and serving
loop are written here; Hugging Face is used at runtime only for the tokenizer
and weight download, and in tests as the reference to match.

## Status

- [x] **Stage 1: correct engine.** KV-cached decoding, sampling, streaming HTTP API
- [ ] **Stage 2: optimizations.** Continuous batching, memory-aware scheduler, prefix reuse
- [ ] **Stage 3: benchmarks and deployment.** Load tests, metrics, Docker, public report

## Run it

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m engine.server
```

The first run downloads about 1 GB of weights. For the larger model, add
`--model Qwen/Qwen2.5-1.5B-Instruct`.

```
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"What is a KV cache?\"}]}"
```

The endpoint is a subset of OpenAI's chat completions: `messages`, `stream`,
`max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, plus `ignore_eos` for
benchmarks. Unsupported options are rejected with a 422. Responses include
`timings` (queue time, time to first token, total). `GET /health` reports status
and queue length. There is no authentication, so it listens on localhost only
by default.

## How it works

| File | Contents |
|---|---|
| `engine/model.py` | Transformer, rotary embeddings, preallocated KV cache, weight loading |
| `engine/sampling.py` | Greedy, temperature, top-k, top-p |
| `engine/engine.py` | Prefill and decode loop, streaming detokenizer |
| `engine/server.py` | HTTP API and the worker thread that owns the GPU |

Requests queue and run one at a time. That is the baseline Stage 2 will improve.

## Tests

```
.venv\Scripts\python -m pytest
```

These compare logits and 100-token greedy output with Hugging Face in float32,
check cached decoding against a full forward pass, and exercise the HTTP API.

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
Stage 3 will replace them with proper load tests. Reproduce with
`python -m bench.baseline`; raw data is in `bench/results/`.
