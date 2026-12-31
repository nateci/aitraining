"""Hugging Face generate() behind the same streaming API, as a benchmark reference.

    python -m bench.hf_server --max-batch 1     one request at a time
    python -m bench.hf_server --max-batch 64    static batching

Static batching pads everything that is waiting into one batch, and starts the next
batch only when every request in this one is done. It supports what bench.load
sends: greedy decoding with a fixed output length.
"""
import argparse
import asyncio
import json
import queue
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, StoppingCriteria
from transformers.integrations import sdpa_attention

from engine.engine import DEFAULT_MODEL, Detokenizer
from engine.model import resolve_model

# With a padding mask, PyTorch's only kernel for grouped-query heads is the slow math
# one. Let Transformers expand the heads in that case, so it gets a fast kernel too.
_use_gqa = sdpa_attention.use_gqa_in_sdpa
sdpa_attention.use_gqa_in_sdpa = lambda mask, *a, **k: mask is None and _use_gqa(mask, *a, **k)


class Job:
    def __init__(self, ids, max_tokens, tokenizer, loop):
        self.ids, self.max_tokens, self.loop = ids, max_tokens, loop
        self.detok = Detokenizer(tokenizer)
        self.count = 0
        self.events = asyncio.Queue()

    def emit(self, kind, value):
        self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))

    def push(self, token) -> bool:
        """Stream one token; return whether the request is complete."""
        if self.count < self.max_tokens:
            self.count += 1
            text = self.detok.push(token)
            if self.count == self.max_tokens:
                text += self.detok.flush()
            if text:
                self.emit("text", text)
            if self.count == self.max_tokens:
                self.emit("done", None)
        return self.count == self.max_tokens


class StreamRows(StoppingCriteria):
    """generate() calls this after every token, and stops when all rows are done."""

    def __init__(self, jobs):
        self.jobs = jobs

    def __call__(self, input_ids, scores, **kwargs):
        done = [job.push(t) for job, t in zip(self.jobs, input_ids[:, -1].tolist())]
        return torch.tensor(done, device=input_ids.device)


def run(model, inbox, max_batch, pad):
    while True:
        jobs = [inbox.get()]
        if max_batch > 1:
            time.sleep(0.02)  # let requests that arrive together share a batch
        while len(jobs) < max_batch and not inbox.empty():
            jobs.append(inbox.get())
        try:
            width = max(len(j.ids) for j in jobs)
            ids = torch.tensor([[pad] * (width - len(j.ids)) + j.ids for j in jobs], device="cuda")
            mask = torch.tensor([[0] * (width - len(j.ids)) + [1] * len(j.ids) for j in jobs], device="cuda")
            model.generate(ids, attention_mask=mask, do_sample=False,
                           max_new_tokens=max(j.max_tokens for j in jobs),
                           stopping_criteria=[StreamRows(jobs)])
        except Exception as e:
            for job in jobs:
                job.emit("error", f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-batch", type=int, default=1)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    path = resolve_model(args.model)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda").eval()
    model.generation_config = GenerationConfig(pad_token_id=tokenizer.pad_token_id)  # no EOS or penalties
    inbox = queue.Queue()
    threading.Thread(target=run, args=(model, inbox, args.max_batch, tokenizer.pad_token_id), daemon=True).start()
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        if not (body.get("stream") and body.get("ignore_eos") and body.get("temperature") == 0):
            raise HTTPException(400, "only streaming greedy requests with ignore_eos are supported")
        ids = tokenizer.apply_chat_template(body["messages"], add_generation_prompt=True)
        job = Job(ids, body["max_tokens"], tokenizer, asyncio.get_running_loop())
        inbox.put(job)

        async def stream():
            while True:
                kind, value = await job.events.get()
                if kind == "error":
                    yield f"data: {json.dumps({'error': {'message': value}})}\n\n"
                    return
                event = {"choices": [{"index": 0, "delta": {"content": value} if value else {}}]}
                if kind == "done":
                    event["usage"] = {"prompt_tokens": len(ids), "completion_tokens": job.count}
                yield f"data: {json.dumps(event)}\n\n"
                if kind == "done":
                    yield "data: [DONE]\n\n"
                    return
        return StreamingResponse(stream(), media_type="text/event-stream")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
