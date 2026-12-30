"""Prometheus metrics, served at GET /metrics."""
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

SECONDS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
TOKEN_SECONDS = (0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.25, 0.5, 1)


class Metrics:
    """Updated by the worker thread; gauges read the engine when scraped."""

    def __init__(self, engine, queued):
        self.registry = r = CollectorRegistry()  # one per app, so tests can build several
        self.requests = Counter("engine_requests", "Finished requests by outcome", ["outcome"], registry=r)
        for outcome in ("stop", "length", "cancelled", "error"):
            self.requests.labels(outcome)  # report 0 from the start
        self.prompt_tokens = Counter("engine_prompt_tokens", "Prompt tokens of started requests", registry=r)
        self.cached_tokens = Counter("engine_cached_prompt_tokens", "Prompt tokens served from the prefix cache", registry=r)
        self.output_tokens = Counter("engine_output_tokens", "Generated tokens", registry=r)
        self.queue = Histogram("engine_queue_seconds", "Arrival to start of prefill", registry=r, buckets=SECONDS)
        self.ttft = Histogram("engine_ttft_seconds", "Arrival to first token", registry=r, buckets=SECONDS)
        self.tpot = Histogram("engine_time_per_output_token_seconds", "Mean gap between tokens after the first, per request",
                              registry=r, buckets=TOKEN_SECONDS)
        self.latency = Histogram("engine_request_seconds", "Arrival to last token", registry=r, buckets=SECONDS)

        cache = lambda: engine.cache
        for name, text, read in (
            ("engine_running_requests", "Requests in the batch", lambda: len(engine.running)),
            ("engine_queued_requests", "Requests waiting to start", queued),
            ("engine_kv_blocks_total", "Cache blocks in the pool", lambda: cache().num_blocks),
            ("engine_kv_blocks_used", "Cache blocks held by running requests", lambda: cache().num_blocks - cache().available),
            ("engine_kv_blocks_idle", "Unused cache blocks kept for prefix reuse", lambda: len(cache().idle)),
        ):
            Gauge(name, text, registry=r).set_function(read)
        self.preemptions = Counter("engine_preemptions", "Requests paused because the cache was full", registry=r)
        self._preemptions_seen = engine.preemptions

    def started(self, job) -> None:
        self.queue.observe(job.started - job.submitted)
        self.prompt_tokens.inc(len(job.seq.prompt_ids))
        self.cached_tokens.inc(job.seq.cached_tokens)

    def finished(self, job, now: float) -> None:
        self.requests.labels(job.seq.finish_reason).inc()
        self.latency.observe(now - job.submitted)
        if len(job.seq.output) > 1:
            self.tpot.observe((now - job.first) / (len(job.seq.output) - 1))

    def count_preemptions(self, total: int) -> None:
        self.preemptions.inc(total - self._preemptions_seen)
        self._preemptions_seen = total

    def render(self) -> bytes:
        return generate_latest(self.registry)
