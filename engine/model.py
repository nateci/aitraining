"""Qwen2/Qwen2.5 decoder and its KV cache, written from scratch.

Module names mirror the Hugging Face checkpoint so weights load by name.
Shapes: B batch, T new tokens, P cached tokens, H heads, D head dim.
"""
import json
from dataclasses import dataclass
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


class KVCache:
    """Preallocated keys/values: one row per sequence, `lens[row]` tokens cached in each."""

    def __init__(self, cfg: ModelConfig, rows: int, max_len: int, device, dtype):
        shape = (cfg.num_hidden_layers, rows, cfg.num_key_value_heads, max_len, cfg.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len
        self.lens = [0] * rows  # values past a row's length are stale and never attended to

    def update(self, layer: int, row: int, positions: torch.Tensor, width: int, k, v):
        """Store k, v [B, H, T, D] at `positions` [B, T] of rows row..row+B.

        Returns the first `width` entries of those rows. `lens` advances in
        Model.forward, once every layer has written.
        """
        B = k.shape[0]
        index = torch.arange(B, device=k.device)[:, None]
        ks, vs = self.k[layer, row : row + B], self.v[layer, row : row + B]
        # Indexing [B,T] rows and positions around the head axis gives [B, T, H, D].
        ks[index, :, positions] = k.transpose(1, 2)
        vs[index, :, positions] = v.transpose(1, 2)
        return ks[:, :, :width], vs[:, :, :width]

    def move(self, src: int, dst: int) -> None:
        n = self.lens[src]
        self.k[:, dst, :, :n] = self.k[:, src, :, :n]
        self.v[:, dst, :, :n] = self.v[:, src, :, :n]
        self.lens[dst] = n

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
        k = k.repeat_interleave(self.repeats, dim=1)
        v = v.repeat_interleave(self.repeats, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and T > 1)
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

    def forward(self, tokens, cache: KVCache | None = None, row: int = 0, last_only: bool = False):
        """tokens [B, T] -> logits [B, T, vocab], or [B, 1, vocab] if last_only.

        With a cache, the B sequences continue cache rows row..row+B, which may
        each hold a different number of tokens.
        """
        B, T = tokens.shape
        past = cache.lens[row : row + B] if cache is not None else [0] * B
        width = max(past) + T
        limit = cache.max_len if cache is not None else self.cos.shape[0]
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
            store = lambda layer, k, v: cache.update(layer, row, positions, width, k, v)

        x = self.embed_tokens(tokens)
        for block in self.layers:
            x = block(x, cos, sin, mask, store)
        if cache is not None:
            cache.lens[row : row + B] = [n + T for n in past]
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
