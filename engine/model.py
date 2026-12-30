"""Qwen2/Qwen2.5 decoder and its KV cache, written from scratch.

Module names mirror the Hugging Face checkpoint so weights load by name.
Shapes: B batch, T new tokens, P cached tokens, H heads, D head dim.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path: Path) -> "ModelConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["model_type"] != "qwen2":
            raise ValueError(f"unsupported model_type {raw['model_type']!r}, expected 'qwen2'")
        if not raw["tie_word_embeddings"] or raw.get("use_sliding_window"):
            raise ValueError("untied embeddings and sliding-window attention are not implemented")
        return cls(**{k: raw[k] for k in cls.__dataclass_fields__})


BLOCK = 32  # tokens per cache block


@dataclass
class CacheRow:
    """One sequence's place in the cache: the blocks it owns, in order, and its length."""

    blocks: list[int] = field(default_factory=list)
    length: int = 0


class KVCache:
    """A pool of fixed-size blocks shared by all sequences.

    Sequences take blocks as they grow, so memory follows actual length instead
    of being reserved for the longest possible sequence.
    """

    def __init__(self, cfg: ModelConfig, tokens: int, device, dtype):
        self.num_blocks = tokens // BLOCK
        shape = (cfg.num_hidden_layers, self.num_blocks, BLOCK, cfg.num_key_value_heads, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.free = list(range(self.num_blocks))

    @staticmethod
    def blocks_for(tokens: int) -> int:
        return -(-tokens // BLOCK)

    def grow(self, row: CacheRow, length: int) -> bool:
        """Give `row` room for `length` tokens. If blocks run out, change nothing."""
        need = self.blocks_for(length) - len(row.blocks)
        if need > len(self.free):
            return False
        for _ in range(need):
            row.blocks.append(self.free.pop())
        return True

    def release(self, row: CacheRow) -> None:
        self.free += row.blocks
        row.blocks, row.length = [], 0

    def update(self, layer: int, table, slots, width: int, k, v):
        """Store k, v [B, H, T, D], then return the first `width` tokens of each row.

        table [B, N] lists each row's blocks; slots [B, T] says where in the pool,
        counted in tokens, each new token goes.
        """
        out = []
        for pool, new in ((self.k[layer], k), (self.v[layer], v)):
            pool.flatten(0, 1)[slots] = new.transpose(1, 2)
            # Attention needs contiguous rows, so gather the blocks: [B, N, BLOCK, H, D].
            out.append(pool[table].flatten(1, 2)[:, :width].transpose(1, 2))
        return out

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        h = x.float()  # squares lose too much precision in bf16
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * h.to(x.dtype)


def rope_table(cfg: ModelConfig, max_len: int, device, dtype):
    """cos/sin for each position, shape [max_len, D]. Computed in float32, then cast."""
    d = cfg.head_dim
    inv_freq = 1.0 / cfg.rope_theta ** (torch.arange(0, d, 2, device=device).float() / d)
    angles = torch.outer(torch.arange(max_len, device=device).float(), inv_freq)
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.layer = layer
        self.head_dim = cfg.head_dim
        self.repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=True)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, mask, store):
        B, T, _ = x.shape
        q, k, v = (
            proj(x).view(B, T, -1, self.head_dim).transpose(1, 2)
            for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if store is not None:
            k, v = store(self.layer, k, v)
        # Grouped-query attention: each KV head serves `repeats` query heads.
        if T == 1:
            # Present those query heads as `repeats` positions of one head. They
            # read the same keys and values, so nothing has to be copied. This
            # matters: copying the whole cache every step dominates large batches.
            q = q.reshape(B, -1, self.repeats, self.head_dim)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            out = out.reshape(B, -1, 1, self.head_dim)
        else:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, layer: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, layer)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, mask, store):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, store)
        return x + self.mlp(self.post_attention_layernorm(x))


class Model(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, tokens, cache: KVCache | None = None, rows: list[CacheRow] | None = None,
                last_only: bool = False):
        """tokens [B, T] -> logits [B, T, vocab], or [B, 1, vocab] if last_only.

        With a cache, sequence i continues rows[i]. Rows may differ in length, and
        must already own blocks for the new tokens (see KVCache.grow).
        """
        B, T = tokens.shape
        past = [r.length for r in rows] if cache is not None else [0] * B
        width = max(past) + T
        limit = self.cos.shape[0]
        if width > limit:
            raise ValueError(f"sequence of {width} tokens exceeds the limit of {limit}")

        steps = torch.arange(width, device=tokens.device)
        positions = torch.tensor(past, device=tokens.device)[:, None] + steps[:T]  # [B, T]
        cos, sin = self.cos[positions][:, None], self.sin[positions][:, None]

        # A token sees its own row up to its own position; anything beyond is
        # another row's width. No mask is needed when a lone token extends rows
        # of equal length, or for plain causal attention over an empty cache.
        mask = None
        if min(past) != max(past) or (T > 1 and past[0] > 0):
            mask = (steps <= positions[..., None])[:, None]  # [B, 1, T, width]

        store = None
        if cache is not None:
            n = cache.blocks_for(width)
            # Shorter rows are padded with block 0; the mask hides whatever it holds.
            table = [r.blocks[:n] + [0] * (n - len(r.blocks)) for r in rows]
            table = torch.tensor(table, device=tokens.device)
            slots = table.gather(1, positions // BLOCK) * BLOCK + positions % BLOCK
            store = lambda layer, k, v: cache.update(layer, table, slots, width, k, v)

        x = self.embed_tokens(tokens)
        for block in self.layers:
            x = block(x, cos, sin, mask, store)
        if cache is not None:
            for r in rows:
                r.length += T
        if last_only:
            x = x[:, -1:]
        return F.linear(self.norm(x), self.embed_tokens.weight)  # tied output head


def resolve_model(name_or_path: str) -> Path:
    if Path(name_or_path).is_dir():
        return Path(name_or_path)
    patterns = ["*.json", "*.safetensors", "merges.txt", "LICENSE"]
    return Path(snapshot_download(name_or_path, allow_patterns=patterns))


def load_model(path: Path, max_len: int, device="cuda", dtype=torch.bfloat16) -> Model:
    cfg = ModelConfig.from_json(path / "config.json")
    if max_len > cfg.max_position_embeddings:
        raise ValueError(f"max_len {max_len} exceeds model limit {cfg.max_position_embeddings}")
    with torch.device("meta"):  # no memory spent on weights about to be replaced
        model = Model(cfg)
    state = {}
    for shard in sorted(path.glob("*.safetensors")):
        for name, tensor in load_file(shard, device=str(device)).items():
            state[name.removeprefix("model.")] = tensor.to(dtype)
    model.load_state_dict(state, strict=True, assign=True)
    model.cos, model.sin = rope_table(cfg, max_len, device, dtype)
    return model.eval().requires_grad_(False)
