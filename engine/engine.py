"""Continuous batching over a shared pool of cache blocks.

Sequences join and leave the running batch at every step. When the pool runs dry,
the newest one gives up its blocks and is recomputed later.
"""
import random
from collections import deque
from collections.abc import Iterator

import torch
from transformers import AutoTokenizer

from .model import BLOCK, CacheRow, KVCache, load_model, resolve_model
from .sampling import SamplingParams, sample

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


class Sequence:
    """One request being generated."""

    def __init__(self, prompt_ids: list[int], params: SamplingParams):
        self.prompt_ids = prompt_ids
        self.params = params
        self.rng = random.Random(params.seed)
        self.output: list[int] = []  # excludes EOS
        self.row = CacheRow()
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

    A driver loops over: next_admission() and start() for one waiting sequence,
    then step() for all running ones.
    """

    def __init__(self, model=DEFAULT_MODEL, max_len=4096, max_batch=64, kv_tokens=65536,
                 device="cuda", dtype=torch.bfloat16):
        if kv_tokens // BLOCK < KVCache.blocks_for(max_len):
            # Preemption relies on the oldest sequence always being able to finish.
            raise ValueError(f"kv_tokens ({kv_tokens}) cannot hold one {max_len}-token sequence")
        path = resolve_model(model)
        self.name = model
        self.device = device
        self.max_len = max_len
        self.max_batch = max_batch
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = load_model(path, max_len, device, dtype)
        self.cache = KVCache(self.model.cfg, kv_tokens, device, dtype)
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []  # oldest admission first
        self.preemptions = 0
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
    def _forward(self, tokens: list[list[int]], seqs: list[Sequence]) -> None:
        """Run new tokens for `seqs` and sample the next token of each."""
        x = torch.tensor(tokens, device=self.device)
        logits = self.model(x, self.cache, [s.row for s in seqs], last_only=True)[:, -1]
        picks = sample(logits, [s.params for s in seqs], [s.rng.random() for s in seqs])
        for seq, token in zip(seqs, picks):
            seq.accept(token, self.eos_ids)
            if seq.finish_reason:
                self.cache.release(seq.row)

    def next_admission(self) -> Sequence | None:
        """The first waiting sequence, if it can start now. Order is never skipped."""
        if not self.waiting or len(self.running) >= self.max_batch:
            return None
        seq = self.waiting[0]
        need = self.cache.blocks_for(len(seq.prompt_ids) + len(seq.output))
        # Leave a spare block per running sequence. Otherwise the newcomer would
        # likely be preempted within a few steps and its prefill wasted.
        if self.running and len(self.cache.free) < need + len(self.running):
            return None
        return seq

    def start(self, seq: Sequence) -> None:
        """Prefill a sequence, produce its next token, and add it to the batch.

        After a preemption this also recomputes the output so far.
        """
        if seq in self.waiting:
            self.waiting.remove(seq)
        self.check(seq.prompt_ids, seq.params)
        tokens = seq.prompt_ids + seq.output
        if not self.cache.grow(seq.row, len(tokens)):
            raise RuntimeError("out of cache blocks")
        try:
            self._forward([tokens], [seq])
        except Exception:
            self.cache.release(seq.row)
            raise
        if not seq.finish_reason:
            self.running.append(seq)

    def step(self) -> None:
        """Produce one token for every running sequence, then drop finished ones."""
        # Oldest first, so the oldest always advances and the engine cannot stall.
        for seq in list(self.running):
            while seq in self.running and not self.cache.grow(seq.row, seq.row.length + 1):
                self._preempt(self.running[-1])
        if not self.running:
            return
        self._forward([[s.output[-1]] for s in self.running], self.running)
        self.running = [s for s in self.running if not s.finish_reason]

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.cache.release(seq.row)
        self.waiting.appendleft(seq)
        self.preemptions += 1

    def remove(self, seq: Sequence) -> None:
        """Drop a sequence that is waiting or running, for example when cancelled."""
        if seq in self.running:
            self.running.remove(seq)
            self.cache.release(seq.row)
        elif seq in self.waiting:
            self.waiting.remove(seq)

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
