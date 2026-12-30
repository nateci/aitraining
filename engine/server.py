"""HTTP API: a subset of OpenAI's chat completions, with streaming.

One worker thread owns the GPU and drives the engine. Request handlers pass it
jobs through a queue.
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
from typing import Literal

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field

from .engine import DEFAULT_MODEL, Detokenizer, Engine, Sequence
from .metrics import Metrics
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


class Job:
    """A request in flight, linking its sequence to the client waiting for it."""

    def __init__(self, seq: Sequence, tokenizer, loop: asyncio.AbstractEventLoop):
        self.seq = seq
        self.detok = Detokenizer(tokenizer)
        self.loop = loop
        self.events: asyncio.Queue = asyncio.Queue()
        self.cancelled = threading.Event()
        self.sent = 0  # output tokens already passed to the detokenizer
        self.submitted = time.perf_counter()
        self.started = self.first = None

    def emit(self, kind: str, value) -> None:
        """Hand an event from the worker thread to the request's event loop."""
        try:
            self.loop.call_soon_threadsafe(self.events.put_nowait, (kind, value))
        except RuntimeError:  # loop closed: the server is shutting down
            self.cancelled.set()

    def publish(self, metrics: Metrics) -> None:
        """Send whatever the last engine step produced."""
        now = time.perf_counter()
        seq = self.seq
        if len(seq.output) == self.sent and not seq.finish_reason:
            return  # waiting, or preempted
        text = "".join(self.detok.push(t) for t in seq.output[self.sent :])
        metrics.output_tokens.inc(len(seq.output) - self.sent)
        self.sent = len(seq.output)
        if self.first is None:
            self.first = now
            metrics.ttft.observe(now - self.submitted)
        if seq.finish_reason:
            text += self.detok.flush()
        if text:
            self.emit("text", text)
        if seq.finish_reason:
            metrics.finished(self, now)
            prompt, completion = len(seq.prompt_ids), len(seq.output)
            self.emit("done", {
                "finish_reason": seq.finish_reason,
                "usage": {
                    "prompt_tokens": prompt,
                    "completion_tokens": completion,
                    "total_tokens": prompt + completion,
                    "prompt_tokens_details": {"cached_tokens": seq.cached_tokens},
                },
                "timings": {
                    "queue_s": self.started - self.submitted,
                    "ttft_s": self.first - self.submitted,
                    "total_s": now - self.submitted,
                },
            })


class Worker:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.inbox: queue.Queue[Job | None] = queue.Queue()  # None wakes it up to stop
        self.jobs: dict[Sequence, Job] = {}  # waiting and running
        self.metrics = Metrics(engine, self.queued)
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="gpu-worker", daemon=True)
        self.thread.start()

    def queued(self) -> int:
        return len(self.engine.waiting) + self.inbox.qsize()

    def stop(self) -> None:
        self.stopping.set()
        self.inbox.put(None)
        self.thread.join(timeout=10)

    def _run(self) -> None:
        while not self.stopping.is_set():
            try:
                self._loop_once()
            except Exception as e:
                # Never let the thread die: every client would wait forever.
                self._fail(list(self.jobs), e)

    def _loop_once(self) -> None:
        self._receive()
        for job in [j for j in self.jobs.values() if j.cancelled.is_set()]:
            self.engine.remove(job.seq)
            del self.jobs[job.seq]
            self.metrics.requests.labels("cancelled").inc()
        # At most one prefill per step: a burst of arrivals then slows running
        # requests down instead of freezing them until every prompt is done.
        self._admit()
        self._step()
        self.metrics.count_preemptions(self.engine.preemptions)
        for job in list(self.jobs.values()):
            self._publish(job)

    def _publish(self, job: Job) -> None:
        job.publish(self.metrics)
        if job.seq.finish_reason:
            del self.jobs[job.seq]

    def _receive(self) -> None:
        try:
            while True:
                job = self.inbox.get(block=not self.jobs)  # sleep only when idle
                if job is None:
                    return
                self.jobs[job.seq] = job
                self.engine.waiting.append(job.seq)
        except queue.Empty:
            pass

    def _admit(self) -> None:
        seq = self.engine.next_admission()
        if seq is None:
            return
        job = self.jobs[seq]
        first_start = job.started is None  # not a restart after a preemption
        if first_start:
            job.started = time.perf_counter()
        try:
            self.engine.start(seq)
        except Exception as e:  # only this request is affected
            self._fail([seq], e)
        else:
            if first_start:
                self.metrics.started(job)
            self._publish(job)  # do not hold the first token back until the next step

    def _step(self) -> None:
        try:
            self.engine.step()
        except Exception as e:  # the batch shares the step, so all of it fails
            self._fail(list(self.engine.running), e)

    def _fail(self, seqs: list[Sequence], e: Exception) -> None:
        log.error("generation failed", exc_info=e)
        for seq in seqs:
            self.engine.remove(seq)
            self.jobs.pop(seq).emit("error", f"{type(e).__name__}: {e}")
            self.metrics.requests.labels("error").inc()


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
        cache = engine.cache
        return {
            "status": "ok",
            "model": engine.name,
            "running": len(engine.running),
            "queued": worker.queued(),
            "kv_blocks_used": cache.num_blocks - cache.available,
            "kv_blocks_idle": len(cache.idle),
            "kv_blocks_total": cache.num_blocks,
            "preemptions": engine.preemptions,
        }

    @app.get("/metrics")
    def metrics():
        return Response(app.state.worker.metrics.render(), media_type=CONTENT_TYPE_LATEST)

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

        job = Job(Sequence(prompt_ids, params), engine.tokenizer, asyncio.get_running_loop())
        app.state.worker.inbox.put(job)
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
    ap.add_argument("--max-batch", type=int, default=64, help="most requests generated at once")
    ap.add_argument("--kv-tokens", type=int, default=65536,
                    help="size of the KV cache, in tokens shared by all requests")
    ap.add_argument("--no-prefix-cache", action="store_true",
                    help="recompute every prompt in full, for benchmarks")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    engine = Engine(args.model, args.max_len, args.max_batch, args.kv_tokens,
                    prefix_cache=not args.no_prefix_cache)
    print(f"KV cache: {engine.cache.num_blocks} blocks, {engine.cache.nbytes / 1e9:.2f} GB")
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
