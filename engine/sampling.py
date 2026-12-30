from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.7  # 0 means greedy
    top_p: float = 0.8
    top_k: int = 20  # 0 means no limit
    seed: int | None = None
    ignore_eos: bool = False  # fixed-length output, for benchmarks


def sample(logits: torch.Tensor, p: SamplingParams, rng: torch.Generator | None) -> int:
    """Pick the next token id from logits of shape [vocab]."""
    if p.temperature == 0:
        return int(logits.argmax())
    probs, ids = torch.softmax(logits.float() / p.temperature, dim=-1).sort(descending=True)
    if p.top_k > 0:
        probs, ids = probs[: p.top_k], ids[: p.top_k]
        probs = probs / probs.sum()
    # Keep the smallest set whose mass reaches top_p. Testing the mass *before*
    # each token means the most likely one always survives.
    probs = probs.masked_fill(probs.cumsum(-1) - probs >= p.top_p, 0.0)
    probs[0] = probs[0].clamp_min(1e-12)
    return int(ids[torch.multinomial(probs, 1, generator=rng)])
