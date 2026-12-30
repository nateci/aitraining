"""Correctness against Hugging Face, and of the KV cache against no cache."""
import random

import pytest
import torch

from engine.engine import Detokenizer
from engine.model import CacheRow, KVCache
from engine.sampling import SamplingParams, sample

PROMPTS = [
    "Hi",
    "Explain how a KV cache speeds up transformer inference.",
    "Write a Python function that checks whether a number is prime.",
    "用中文介绍一下北京。",
    "Summarize this: " + "The quick brown fox jumps over the lazy dog. " * 60,
]


def ids_for(engine, prompt):
    return engine.encode_chat([{"role": "user", "content": prompt}])


@pytest.mark.parametrize("prompt", PROMPTS, ids=range(len(PROMPTS)))
@torch.inference_mode()
def test_logits_match_hf(engine, hf, prompt):
    x = torch.tensor([ids_for(engine, prompt)], device="cuda")
    torch.testing.assert_close(engine.model(x), hf(x).logits, atol=2e-3, rtol=1e-3)


@pytest.mark.parametrize("prompt", PROMPTS, ids=range(len(PROMPTS)))
def test_greedy_tokens_match_hf(engine, hf, prompt):
    ids = ids_for(engine, prompt)
    x = torch.tensor([ids], device="cuda")
    out = hf.generate(
        x, attention_mask=torch.ones_like(x), max_new_tokens=100, do_sample=False,
        eos_token_id=list(engine.eos_ids), pad_token_id=151643,
    )[0, len(ids):].tolist()
    if out[-1] in engine.eos_ids:
        out.pop()
    assert list(engine.generate(ids, SamplingParams(max_tokens=100, temperature=0))) == out


@pytest.mark.parametrize("chunks", [[1] * 40, [25] + [1] * 15, [10, 17, 1, 12]])
@torch.inference_mode()
def test_cache_matches_full_forward(engine, chunks):
    x = torch.tensor([ids_for(engine, PROMPTS[-1])[:40]], device="cuda")
    cache, row = KVCache(engine.model.cfg, 128, "cuda", torch.float32), CacheRow()
    cache.grow(CacheRow(), 1)  # another owner, so this row does not start at the pool's end
    parts = []
    for chunk in x.split(chunks, dim=1):
        assert cache.grow(row, row.length + chunk.shape[1])
        parts.append(engine.model(chunk, cache, [row]))
    torch.testing.assert_close(torch.cat(parts, 1), engine.model(x), atol=2e-3, rtol=1e-3)


def test_no_state_leaks_between_requests(engine):
    p = SamplingParams(max_tokens=30, temperature=0)
    ids = ids_for(engine, PROMPTS[1])
    first = list(engine.generate(ids, p))
    list(engine.generate(ids_for(engine, PROMPTS[-1]), p))
    assert list(engine.generate(ids, p)) == first


def test_seed_reproduces_output(engine):
    ids = ids_for(engine, "Tell me a story.")
    run = lambda seed: list(engine.generate(ids, SamplingParams(40, 1.0, 1.0, 0, seed)))
    assert run(1) == run(1) != run(2)


def test_context_limit(engine):
    with pytest.raises(ValueError, match="context limit"):
        next(engine.generate([1] * 2000, SamplingParams(max_tokens=100)))


def draws(probs, n=4000, **kw):
    rng = random.Random(0)
    p = SamplingParams(**{"temperature": 1.0, "top_p": 1.0, "top_k": 0, **kw})
    logits = torch.tensor(probs).log().expand(n, -1)
    out = torch.tensor(sample(logits, [p] * n, [rng.random() for _ in range(n)]))
    return (torch.bincount(out, minlength=len(probs)) / n).tolist()


def test_sampling_distribution():
    probs = [0.1, 0.5, 0.15, 0.25]
    assert draws(probs) == pytest.approx(probs, abs=0.03)
    assert draws(probs, top_k=2) == pytest.approx([0, 2 / 3, 0, 1 / 3], abs=0.03)
    assert draws(probs, top_p=0.7) == pytest.approx([0, 2 / 3, 0, 1 / 3], abs=0.03)
    assert draws(probs, top_p=0.01) == [0, 1, 0, 0]
    assert draws(probs, temperature=0) == [0, 1, 0, 0]


def test_mixed_params_in_one_batch():
    logits = torch.tensor([0.1, 0.5, 0.15, 0.25]).log().expand(4, -1)
    params = [SamplingParams(temperature=0), SamplingParams(temperature=1, top_p=1, top_k=0),
              SamplingParams(temperature=1, top_p=1, top_k=2), SamplingParams(temperature=1, top_p=0.01)]
    alone = [sample(logits[:1], [p], [0.99])[0] for p in params]
    assert sample(logits, params, [0.99] * 4) == alone == [1, 0, 3, 1]


def test_detokenizer_multibyte(engine):
    text = "Hello 🧑‍🚀 世界! naïve café 𝔘𝔫𝔦\n  indented"
    detok = Detokenizer(engine.tokenizer)
    pieces = [detok.push(t) for t in engine.tokenizer.encode(text)]
    assert "".join(pieces) + detok.flush() == text
    assert not any("\ufffd" in p for p in pieces)
