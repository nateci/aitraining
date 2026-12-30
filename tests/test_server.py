import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from engine.sampling import SamplingParams
from engine.engine import Sequence
from engine.server import Job, create_app

URL = "/v1/chat/completions"


def body(content="Count from 1 to 10.", **kw):
    msgs = [{"role": "user", "content": content}]
    return {"messages": msgs, "temperature": 0, "max_tokens": 40, **kw}


@pytest.fixture(scope="module")
def client(engine):
    with TestClient(create_app(engine)) as c:
        yield c


def read_stream(client, req):
    with client.stream("POST", URL, json={**req, "stream": True}) as r:
        assert r.status_code == 200
        data = [line[6:] for line in r.iter_lines() if line]
    assert data[-1] == "[DONE]"
    return [json.loads(d) for d in data[:-1]]


def test_matches_engine_and_stream(client, engine):
    ids = engine.encode_chat(body()["messages"])
    expected = engine.tokenizer.decode(
        list(engine.generate(ids, SamplingParams(max_tokens=40, temperature=0)))
    )
    r = client.post(URL, json=body()).json()
    assert r["choices"][0]["message"]["content"] == expected
    assert r["usage"]["prompt_tokens"] == len(ids)
    chunks = read_stream(client, body())
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == expected
    assert chunks[-1]["choices"][0]["finish_reason"] == r["choices"][0]["finish_reason"]


def test_concurrent_requests_do_not_mix(client):
    prompts = [f"What is {n} plus {n}?" for n in range(6)]
    alone = [client.post(URL, json=body(p)).json()["choices"] for p in prompts]
    with ThreadPoolExecutor(6) as pool:
        together = list(pool.map(lambda p: client.post(URL, json=body(p)).json()["choices"], prompts))
    assert together == alone


def test_cancelled_request_leaves_the_batch(client, engine):
    worker = client.app.state.worker
    loop = asyncio.new_event_loop()
    seq = Sequence(engine.encode_chat(body()["messages"]), SamplingParams(1500, 0, ignore_eos=True))
    job = Job(seq, engine.tokenizer, loop)
    worker.inbox.put(job)
    wait_for(lambda: engine.running == [seq] and len(seq.output) > 3)
    before = scrape(client)
    assert before["engine_running_requests"] == 1 and before["engine_kv_blocks_used"] > 0
    job.cancelled.set()
    wait_for(lambda: not worker.jobs)
    assert engine.running == [] and not seq.finish_reason
    assert engine.cache.available == engine.cache.num_blocks
    cancelled = 'engine_requests_total{outcome="cancelled"}'
    assert scrape(client)[cancelled] == before[cancelled] + 1
    loop.close()


def wait_for(condition, timeout=20):
    deadline = time.time() + timeout
    while not condition():
        assert time.time() < deadline, "timed out"
        time.sleep(0.01)


def test_reports_cached_tokens(client):
    req = body("A long question, unique to this test. " * 20)
    first, second = (client.post(URL, json=req).json() for _ in range(2))
    cached = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in (first, second)]
    prompt = first["usage"]["prompt_tokens"]
    assert cached[0] < 64 and prompt - 32 <= cached[1] < prompt
    assert first["choices"] == second["choices"]


def scrape(client):
    r = client.get("/metrics")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    return {k: float(v) for k, v in (
        line.rsplit(" ", 1) for line in r.text.splitlines() if not line.startswith("#"))}


def test_metrics_match_responses(client, engine):
    before = scrape(client)
    long = "A long prompt for the metrics test. " * 20
    replies = [client.post(URL, json=body(long, max_tokens=n, ignore_eos=True)).json() for n in (1, 20, 30)]
    client.post(URL, json=body("Reply with only the word yes.", max_tokens=50))  # ends on EOS
    wait_for(lambda: not client.app.state.worker.jobs)
    after = scrape(client)
    change = lambda name: after[name] - before[name]
    usage = [r["usage"] for r in replies]
    assert change('engine_requests_total{outcome="length"}') == 3
    assert change('engine_requests_total{outcome="stop"}') == 1
    assert change("engine_output_tokens_total") >= 51
    assert change("engine_prompt_tokens_total") > sum(u["prompt_tokens"] for u in usage)
    assert change("engine_cached_prompt_tokens_total") >= sum(
        u["prompt_tokens_details"]["cached_tokens"] for u in usage) > 0
    for name in ("queue", "ttft", "request"):
        assert change(f"engine_{name}_seconds_count") == 4
    assert change("engine_time_per_output_token_seconds_count") in (2, 3)  # needs 2+ tokens
    assert after["engine_kv_blocks_total"] == engine.cache.num_blocks
    assert after["engine_kv_blocks_used"] == after["engine_running_requests"] == after["engine_queued_requests"] == 0


def test_finish_reasons(client):
    r = client.post(URL, json=body("Say hi.", max_tokens=2)).json()
    assert r["choices"][0]["finish_reason"] == "length"
    assert r["usage"]["completion_tokens"] == 2
    r = client.post(URL, json=body("Reply with only the word yes.", max_tokens=100)).json()
    assert r["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("req,status", [
    (body(max_tokens=99999), 400),
    (body(max_tokens=0), 422),
    (body(temperature=-1), 422),
    (body(stop=["x"]), 422),  # unsupported, so refused rather than ignored
    ({"messages": []}, 422),
])
def test_bad_requests(client, req, status):
    assert client.post(URL, json=req).status_code == status


def test_worker_survives_a_failure(client, engine, monkeypatch):
    def boom(*a):
        raise RuntimeError("boom")
    for method in ("start", "step", "next_admission"):
        with monkeypatch.context() as m:
            m.setattr(engine, method, boom)
            errors = scrape(client)['engine_requests_total{outcome="error"}']
            assert client.post(URL, json=body()).status_code == 500
            wait_for(lambda: scrape(client)['engine_requests_total{outcome="error"}'] == errors + 1)
    assert client.get("/health").json()["status"] == "ok"
    assert client.post(URL, json=body()).status_code == 200
