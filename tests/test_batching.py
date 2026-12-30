"""Batching must not change what any request generates."""
import pytest

from engine.engine import Sequence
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


@pytest.mark.parametrize("steps_between_arrivals", [0, 1, 4])
def test_batched_output_equals_alone(engine, requests, alone, steps_between_arrivals):
    seqs = [Sequence(*r) for r in requests]
    for seq in seqs:
        while not engine.has_room:
            engine.step()
        engine.start(seq)
        for _ in range(steps_between_arrivals):
            engine.step()
    while engine.running:
        engine.step()
    assert [s.output for s in seqs] == alone
    assert seqs[6].finish_reason == "stop" and seqs[0].finish_reason == "length"


def test_removal_does_not_disturb_others(engine, requests, alone):
    seqs = [Sequence(*r) for r in requests[:4]]
    for seq in seqs:
        engine.start(seq)
    for _ in range(3):
        engine.step()
    engine.remove(seqs[0])  # the last row moves into row 0
    while engine.running:
        engine.step()
    assert [s.output for s in seqs[1:]] == alone[1:4]


def test_full_batch_is_refused(engine, requests):
    seqs = [Sequence(requests[0][0], requests[0][1]) for _ in range(engine.max_batch)]
    for seq in seqs:
        engine.start(seq)
    with pytest.raises(RuntimeError, match="full"):
        engine.start(Sequence(*requests[0]))
    for seq in seqs:
        engine.remove(seq)
    assert engine.running == []
