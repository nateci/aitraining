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


def sample(logits: torch.Tensor, params: list[SamplingParams], uniforms: list[float]) -> list[int]:
    """Pick the next token for each row of logits [B, vocab].

    `uniforms` holds one random number in [0, 1) per row. Each request draws from
    its own seeded stream, so its choices do not depend on who shares the batch.
    """
    if all(p.temperature == 0 for p in params):
        return logits.argmax(-1).tolist()
    vocab = logits.shape[-1]
    # Greedy is top_k=1. The temperature is then irrelevant but must not be 0.
    ks = [1 if p.temperature == 0 else min(p.top_k or vocab, vocab) for p in params]
    column = lambda xs: torch.tensor(xs, device=logits.device)[:, None]
    top, ids = logits.topk(max(ks), dim=-1)  # sorted, most likely first
    top = top.double()  # cumulative sums over the whole vocabulary drift in float32
    rank = torch.arange(max(ks), device=logits.device)
    top = top.masked_fill(rank >= column(ks), -torch.inf)
    probs = torch.softmax(top / column([p.temperature or 1.0 for p in params]), dim=-1)
    # Keep the smallest set whose mass reaches top_p. Testing the mass *before*
    # each token means the most likely one always survives.
    before = probs.cumsum(-1) - probs
    probs = probs.masked_fill((before >= column([p.top_p for p in params])) & (rank > 0), 0.0)
    # Inverse CDF: first token whose cumulative mass exceeds u * total.
    cdf = probs.cumsum(-1)
    pick = (cdf <= column(uniforms) * cdf[:, -1:]).sum(-1, keepdim=True)
    pick = pick.minimum((probs > 0).sum(-1, keepdim=True) - 1)  # guard against rounding
    return ids.gather(-1, pick)[:, 0].tolist()
