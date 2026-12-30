"""Continuous batching: sequences join and leave the running batch at every step."""
import random
from collections.abc import Iterator

import torch
from transformers import AutoTokenizer

from .model import KVCache, load_model, resolve_model
from .sampling import SamplingParams, sample

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Sequence:
    """One request being generated."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams):
        self.prompt_ids = prompt_ids
        self.params = params
        self.rng = random.Random(params.seed)
        self.output: list[int] = []  # excludes EOS
        self.finish_reason: str | None = None  # "stop" or "length" once finished

    def accept(self, token: int, eos_ids: set[int]) -> None:
        if token in eos_ids and not self.params.ignore_eos:
            self.finish_reason = "stop"
            return
        self.output.append(token)
        if len(self.output) == self.params.max_tokens:
            self.finish_reason = "length"


class Engine:
    """Not thread-safe: one thread must make every call that touches the GPU.

    `running[i]` always occupies cache row i, so the batch is a plain slice of
    the cache with no gaps.
    """

    def __init__(self, model=DEFAULT_MODEL, max_len=4096, max_batch=16, device="cuda",
                 dtype=torch.bfloat16):
        path = resolve_model(model)
        self.name = model
        self.device = device
        self.max_len = max_len
        self.max_batch = max_batch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = load_model(path, max_len, device, dtype)
        self.cache = KVCache(self.model.cfg, max_batch, max_len, device, dtype)
        self.running: list[Sequence] = []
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

    @property
    def has_room(self) -> bool:
        return len(self.running) < self.max_batch

    @torch.inference_mode()
    def _forward(self, tokens: list[list[int]], row: int, seqs: list[Sequence]) -> None:
        """Run new tokens for `seqs`, which hold cache rows from `row`, and sample."""
        x = torch.tensor(tokens, device=self.device)
        logits = self.model(x, self.cache, row, last_only=True)[:, -1]
        picks = sample(logits, [s.params for s in seqs], [s.rng.random() for s in seqs])
        for seq, token in zip(seqs, picks):
            seq.accept(token, self.eos_ids)

    def start(self, seq: Sequence) -> None:
        """Prefill a prompt, produce its first token, and add it to the batch."""
        self.check(seq.prompt_ids, seq.params)
        if not self.has_room:
            raise RuntimeError("batch is full")
        row = len(self.running)
        self.cache.lens[row] = 0
        self._forward([seq.prompt_ids], row, [seq])
        if not seq.finish_reason:
            self.running.append(seq)

    def step(self) -> None:
        """Produce one token for every running sequence, then drop finished ones."""
        batch = list(self.running)
        if not batch:
            return
        self._forward([[s.output[-1]] for s in batch], 0, batch)
        for seq in batch:
            if seq.finish_reason:
                self.remove(seq)

    @torch.inference_mode()
    def remove(self, seq: Sequence) -> None:
        """Take a sequence out, moving the last row into its place."""
        row, last = self.running.index(seq), len(self.running) - 1
        if row != last:
            self.cache.move(last, row)
            self.running[row] = self.running[last]
        self.running.pop()

    def generate(self, prompt_ids: list[int], p: SamplingParams) -> Iterator[int]:
        """Yield the tokens of a single request. For scripts and tests."""
        seq = Sequence(prompt_ids, p)
        self.start(seq)
        try:
            yield from seq.output
            while not seq.finish_reason:
                n = len(seq.output)
                self.step()
                yield from seq.output[n:]
        finally:
            if seq in self.running:
                self.remove(seq)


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
