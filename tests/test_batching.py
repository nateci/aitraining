"""Batching and preemption must not change what any request generates."""
import pytest
import torch

from engine.engine import Sequence
from engine.model import BLOCK, KVCache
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


@pytest.fixture(scope="module")
def requests(engine):
    return [(engine.encode_chat([{"role": "user", "content": c}]), p) for c, p in REQUESTS]


@pytest.fixture(scope="module")
def alone(engine, requests):
    return [list(engine.generate(ids, p)) for ids, p in requests]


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
        held = [b for s in engine.running for b in s.row.blocks]
        assert sorted(held + engine.cache.free) == list(range(engine.cache.num_blocks))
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
    return requests, [list(engine.generate(*r)) for r in requests]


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
    taken, engine.cache.free = engine.cache.free, []
    assert engine.next_admission() is None  # no memory
    engine.cache.free = taken
    for seq in seqs:
        engine.remove(seq)
    assert len(engine.cache.free) == engine.cache.num_blocks and not engine.waiting
    assert engine.running == []
