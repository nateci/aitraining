"""Single-request generation: prefill the prompt, then decode one token at a time."""
from collections.abc import Iterator

import torch
from transformers import AutoTokenizer

from .model import KVCache, load_model, resolve_model
from .sampling import SamplingParams, sample

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Engine:
    """Not thread-safe: there is one KV cache, so run one generation at a time."""

    def __init__(self, model=DEFAULT_MODEL, max_len=4096, device="cuda", dtype=torch.bfloat16):
        path = resolve_model(model)
        self.name = model
        self.device = device
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = load_model(path, max_len, device, dtype)
        self.cache = KVCache(self.model.cfg, 1, max_len, device, dtype)
        self.eos_ids = {
            self.tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")
        }

    def encode_chat(self, messages: list[dict]) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return self.tokenizer.encode(text)

    def check(self, prompt_ids: list[int], p: SamplingParams) -> None:
        if not prompt_ids:
            raise ValueError("prompt is empty")
        if len(prompt_ids) + p.max_tokens > self.max_len:
            raise ValueError(
                f"prompt ({len(prompt_ids)} tokens) + max_tokens ({p.max_tokens}) "
                f"exceeds the context limit of {self.max_len}"
            )

    @torch.inference_mode()
    def _step(self, ids: list[int], p: SamplingParams, rng) -> int:
        tokens = torch.tensor([ids], device=self.device)
        logits = self.model(tokens, self.cache, last_only=True)
        return sample(logits[0, -1], p, rng)

    def generate(self, prompt_ids: list[int], p: SamplingParams) -> Iterator[int]:
        """Yield token ids until EOS (not yielded) or max_tokens."""
        self.check(prompt_ids, p)
        rng = None
        if p.temperature > 0:
            rng = torch.Generator(self.device)
            rng.manual_seed(p.seed) if p.seed is not None else rng.seed()
        self.cache.reset()
        ids = prompt_ids  # the first step is prefill; after that, one token per step
        for _ in range(p.max_tokens):
            token = self._step(ids, p, rng)
            if token in self.eos_ids and not p.ignore_eos:
                return
            yield token
            ids = [token]


class Detokenizer:
    """Turn a token stream into text, holding back incomplete UTF-8 characters."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids: list[int] = []
        self.start = 0  # decode from here, for context
        self.sent = 0  # tokens before this have been emitted

    def _new_text(self) -> str:
        decode = self.tokenizer.decode
        before = decode(self.ids[self.start : self.sent], skip_special_tokens=True)
        return decode(self.ids[self.start :], skip_special_tokens=True)[len(before) :]

    def push(self, token: int) -> str:
        self.ids.append(token)
        text = self._new_text()
        if text.endswith("\ufffd"):  # partway through a multi-byte character
            return ""
        self.start, self.sent = self.sent, len(self.ids)
        return text

    def flush(self) -> str:
        text = self._new_text()
        self.start = self.sent = len(self.ids)
        return text
