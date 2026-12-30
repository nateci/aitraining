"""HTTP API: a subset of OpenAI's chat completions, with streaming.

One worker thread owns the GPU and takes requests from a queue in order.
"""
import argparse
import asyncio
import json
import logging
import queue
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from .engine import DEFAULT_MODEL, Detokenizer, Engine
from .sampling import SamplingParams

log = logging.getLogger("engine")


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    # Reject unsupported options instead of silently ignoring them.
    model_config = ConfigDict(extra="forbid")
    messages: list[Message] = Field(min_length=1)
    model: str | None = None  # accepted for client compatibility; one model is served
    stream: bool = False
    max_tokens: int = Field(256, ge=1)
    temperature: float = Field(0.7, ge=0, le=2)
    top_p: float = Field(0.8, gt=0, le=1)
    top_k: int = Field(20, ge=0)
    seed: int | None = Field(None, ge=0, lt=2**63)
    ignore_eos: bool = False


@dataclass
class Job:
    prompt_ids: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    events: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    submitted: float = field(default_factory=time.perf_counter)

    def emit(self, kind: str, value) -> None:
        """Hand an event from the worker thread to the request's event loop."""
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))
        except RuntimeError:  # loop closed: the server is shutting down
            self.cancelled.set()


class Worker:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="gpu-worker", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping.set()
        self.jobs.put(None)
        self.thread.join(timeout=10)

    def _run(self) -> None:
        while (job := self.jobs.get()) is not None:
            if job.cancelled.is_set():
                continue
            try:
                self._generate(job)
            except Exception as e:  # one bad request must not kill the worker
                log.exception("generation failed")
                job.emit("error", f"{type(e).__name__}: {e}")

    def _generate(self, job: Job) -> None:
        started = time.perf_counter()
        first = None
        count = 0
        detok = Detokenizer(self.engine.tokenizer)
        for token in self.engine.generate(job.prompt_ids, job.params):
            if first is None:
                first = time.perf_counter()
            count += 1
            if text := detok.push(token):
                job.emit("text", text)
            if job.cancelled.is_set() or self.stopping.is_set():
                break
        ended = time.perf_counter()
        if text := detok.flush():
            job.emit("text", text)
        job.emit("done", {
            "finish_reason": "length" if count == job.params.max_tokens else "stop",
            "usage": {
                "prompt_tokens": len(job.prompt_ids),
                "completion_tokens": count,
                "total_tokens": len(job.prompt_ids) + count,
            },
            "timings": {
                "queue_s": started - job.submitted,
                "ttft_s": (first or ended) - job.submitted,
                "total_s": ended - job.submitted,
            },
        })


def create_app(engine: Engine) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.worker = Worker(engine)
        yield
        await asyncio.to_thread(app.state.worker.stop)

    app = FastAPI(title="Inference engine", lifespan=lifespan)

    @app.get("/health")
    async def health():
        worker = app.state.worker
        if not worker.thread.is_alive():
            raise HTTPException(503, "GPU worker is not running")
        return {"status": "ok", "model": engine.name, "queued": worker.jobs.qsize()}

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest):
        params = SamplingParams(
            req.max_tokens, req.temperature, req.top_p, req.top_k, req.seed, req.ignore_eos
        )
        prompt_ids = engine.encode_chat([m.model_dump() for m in req.messages])
        try:
            engine.check(prompt_ids, params)
        except ValueError as e:
            raise HTTPException(400, str(e))

        job = Job(prompt_ids, params, asyncio.get_running_loop())
        app.state.worker.jobs.put(job)
        base = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "created": int(time.time()),
            "model": engine.name,
        }
        if req.stream:
            return StreamingResponse(stream(job, base), media_type="text/event-stream")

        text = ""
        try:
            while True:
                kind, value = await job.events.get()
                if kind == "error":
                    raise HTTPException(500, value)
                if kind == "done":
                    break
                text += value
        finally:
            job.cancelled.set()
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": value.pop("finish_reason")}
        return {**base, "object": "chat.completion", "choices": [choice], **value}

    async def stream(job: Job, base: dict):
        def sse(delta, finish_reason=None, **extra):
            choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
            body = {**base, "object": "chat.completion.chunk", "choices": [choice], **extra}
            return f"data: {json.dumps(body)}\n\n"

        try:
            yield sse({"role": "assistant", "content": ""})
            while True:
                kind, value = await job.events.get()
                if kind == "text":
                    yield sse({"content": value})
                elif kind == "error":
                    yield f"data: {json.dumps({'error': {'message': value}})}\n\n"
                    return
                else:
                    yield sse({}, value.pop("finish_reason"), **value)
                    yield "data: [DONE]\n\n"
                    return
        finally:
            job.cancelled.set()  # client went away: stop spending GPU time on it

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face id or local folder")
    ap.add_argument("--max-len", type=int, default=4096, help="prompt + output token limit")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(Engine(args.model, args.max_len)), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
