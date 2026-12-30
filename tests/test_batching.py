"""Batching, preemption and prefix reuse must not change what any request generates."""
from collections import Counter

import pytest
import torch

from engine.engine import Sequence
from engine.model import BLOCK, CacheRow, KVCache
from engine.sampling import SamplingParams

GREEDY = dict(temperature=0, ignore_eos=True)
# Very different prompt lengths and output lengths, so rows are padded unevenly
# and finish at different times. More requests than the 6 rows, so rows get reused.
REQUESTS = [
    ("Hi", SamplingParams(40, **GREEDY)),
    ("Summarize: " + "The quick brown fox jumps over the lazy dog. " * 60, SamplingParams(9, **GREEDY)),
    ("Explain how a KV cache works.", SamplingParams(25, temperature=0.9, top_p=0.95, top_k=50, seed=7)),
    ("Write a prime number checker in Python.", SamplingParams(33, **GREEDY)),
    ("用中文介绍一下北京。", SamplingParams(1, **GREEDY)),
    ("Tell me a story.", SamplingParams(30, temperature=1.2, top_p=1.0, top_k=0, seed=3)),
    ("Reply with only the word yes.", SamplingParams(50, temperature=0)),  # ends on EOS
    ("List the planets. " * 20, SamplingParams(21, **GREEDY)),
    ("What is 2 + 2?", SamplingParams(17, **GREEDY)),
]


def generate_alone(engine, requests):
    """Reference outputs: one request at a time, with nothing reused."""
    engine.prefix_cache = False
    try:
        return [list(engine.generate(*r)) for r in requests]
    finally:
        engine.prefix_cache = True


@pytest.fixture(scope="module")
def requests(engine):
    return [(engine.encode_chat([{"role": "user", "content": c}]), p) for c, p in REQUESTS]


@pytest.fixture(scope="module")
def alone(engine, requests):
    return generate_alone(engine, requests)


def check_blocks(engine):
    """Every block is in exactly one state, and reference counts are right."""
    cache = engine.cache
    held = Counter(b for s in engine.running for b in s.row.blocks)
    assert sorted([*held, *cache.free, *cache.idle]) == list(range(cache.num_blocks))
    assert cache.refs == [held[b] for b in range(cache.num_blocks)]
    assert cache.keys == {b: k for k, b in cache.published.items()}
    assert set(cache.idle) <= set(cache.keys) and not set(cache.free) & set(cache.keys)


def run(engine, seqs, steps_between_arrivals=0):
    """Drive the engine like the server does, checking block accounting throughout."""
    arrivals = list(seqs)
    steps = 0
    while arrivals or engine.waiting or engine.running:
        while arrivals and steps >= steps_between_arrivals * (len(seqs) - len(arrivals)):
            engine.waiting.append(arrivals.pop(0))
        if seq := engine.next_admission():
            engine.start(seq)
        engine.step()
        steps += 1
        check_blocks(engine)
        assert steps < 5000, "engine is stuck"


@pytest.mark.parametrize("steps_between_arrivals", [0, 1, 4])
def test_batched_output_equals_alone(engine, requests, alone, steps_between_arrivals):
    seqs = [Sequence(*r) for r in requests]
    run(engine, seqs, steps_between_arrivals)
    assert [s.output for s in seqs] == alone
    assert seqs[6].finish_reason == "stop" and seqs[0].finish_reason == "length"


@pytest.fixture(scope="module")
def growing(engine):
    """Short prompts that all grow to 4-5 blocks, with what each produces alone."""
    requests = []
    for i, city in enumerate(["Paris", "Rome", "Cairo", "Lima", "Oslo", "Seoul"]):
        ids = engine.encode_chat([{"role": "user", "content": f"Tell me about {city}."}])
        p = SamplingParams(100, temperature=i % 2, top_p=0.95, top_k=50, seed=i, ignore_eos=True)
        assert KVCache.blocks_for(len(ids) + p.max_tokens) <= 5
        requests.append((ids, p))
    return requests, generate_alone(engine, requests)


@pytest.mark.parametrize("blocks", [5, 7, 12])
def test_preemption_does_not_change_output(engine, growing, monkeypatch, blocks):
    # Everyone is admitted early, then memory runs out. The smallest pool holds
    # exactly one finished sequence.
    requests, alone = growing
    small = KVCache(engine.model.cfg, blocks * BLOCK, "cuda", torch.float32)
    monkeypatch.setattr(engine, "cache", small)
    monkeypatch.setattr(engine, "preemptions", 0)
    seqs = [Sequence(*r) for r in requests]
    run(engine, seqs)
    assert engine.preemptions > 0  # otherwise this tests nothing
    assert [s.output for s in seqs] == alone


def test_removal_does_not_disturb_others(engine, requests, alone):
    seqs = [Sequence(*r) for r in requests[:4]]
    for seq in seqs:
        engine.start(seq)
    for _ in range(3):
        engine.step()
    engine.remove(seqs[0])
    while engine.running:
        engine.step()
    assert [s.output for s in seqs[1:]] == alone[1:4]


def test_admission_limits(engine, requests):
    seqs = [Sequence(*requests[0]) for _ in range(engine.max_batch + 1)]
    engine.waiting.extend(seqs)
    for seq in seqs[:-1]:
        assert engine.next_admission() is seq
        engine.start(seq)
    assert engine.next_admission() is None  # batch is full
    engine.remove(seqs[0])
    assert engine.next_admission() is seqs[-1]
    hog = CacheRow()
    assert engine.cache.grow(hog, engine.cache.available * BLOCK)
    assert engine.next_admission() is None  # no memory
    engine.cache.release(hog)
    for seq in seqs:
        engine.remove(seq)
    assert engine.cache.available == engine.cache.num_blocks and not engine.waiting
    assert engine.running == []


def fresh_cache(engine, monkeypatch, blocks=200):
    cache = KVCache(engine.model.cfg, blocks * BLOCK, "cuda", torch.float32)
    monkeypatch.setattr(engine, "cache", cache)
    monkeypatch.setattr(engine, "preemptions", 0)
    return cache


@pytest.fixture(scope="module")
def shared(engine):
    """Six requests with the same 100-token start, then different questions."""
    prefix = engine.tokenizer.encode("You are a helpful guide to world cities. " * 30)[:100]
    requests = []
    for i, city in enumerate(["Paris", "Rome", "Cairo", "Lima", "Oslo", "Seoul"]):
        ids = prefix + engine.tokenizer.encode(f" Question: what is {city} known for? Answer:")
        requests.append((ids, SamplingParams(50, temperature=i % 2, seed=i, ignore_eos=True)))
    return requests, generate_alone(engine, requests)


@pytest.mark.parametrize("blocks", [200, 12, 6])  # ample, tight, one sequence's worth
def test_shared_prefix_does_not_change_output(engine, shared, monkeypatch, blocks):
    requests, alone = shared
    fresh_cache(engine, monkeypatch, blocks)
    for _ in range(2):  # the second round starts from a used cache
        seqs = [Sequence(*r) for r in requests]
        run(engine, seqs)
        assert [s.output for s in seqs] == alone
    if blocks == 12:
        assert engine.preemptions > 0
    if blocks == 200:
        assert all(s.cached_tokens >= 96 for s in seqs)


def test_running_sequences_share_blocks(engine, shared, monkeypatch):
    cache = fresh_cache(engine, monkeypatch)
    seqs = [Sequence(*r) for r in shared[0]]
    for seq in seqs:
        engine.start(seq)
    assert [s.cached_tokens for s in seqs] == [0] + [96] * 5
    assert len({tuple(s.row.blocks[:3]) for s in seqs}) == 1
    assert cache.refs[seqs[0].row.blocks[0]] == 6
    for seq in seqs:
        engine.remove(seq)
    check_blocks(engine)


def test_next_chat_turn_reuses_the_answer(engine, shared, monkeypatch):
    fresh_cache(engine, monkeypatch)
    ids, p = shared[0][0]
    answer = list(engine.generate(ids, p))
    follow_up = ids + answer + engine.tokenizer.encode(" And what about its food?")
    seq = Sequence(follow_up, p)
    run(engine, [seq])
    # The last answer token was never fed to the model, so it is not cached.
    assert seq.cached_tokens == (len(ids) + len(answer) - 1) // BLOCK * BLOCK
    assert [seq.output] == generate_alone(engine, [(follow_up, p)])


def test_prompt_ending_on_a_block_boundary(engine, shared, monkeypatch):
    fresh_cache(engine, monkeypatch)
    request = (shared[0][0][0][:96], SamplingParams(10, **GREEDY))
    alone = generate_alone(engine, [request])
    seqs = [Sequence(*request) for _ in range(2)]
    for seq in seqs:
        run(engine, [seq])
    assert [s.output for s in seqs] == alone * 2
    assert seqs[1].cached_tokens == 64  # not 96: something must be left to compute


def test_different_start_is_not_reused(engine, shared, monkeypatch):
    cache = fresh_cache(engine, monkeypatch)
    ids, p = shared[0][0]
    list(engine.generate(ids, p))
    assert len(cache.match(ids)) == 3
    assert cache.match([ids[0] + 1] + ids[1:]) == []  # later blocks are identical
