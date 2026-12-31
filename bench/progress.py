"""A local page showing how a bench.compare run is going. It only reads log files.

    python -m bench.progress --log rounds.txt --gpu gpu.csv --rounds 3

--log is the combined output of the rounds. --gpu is the output of
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm --format=csv,noheader -l 1
"""
import argparse
import json
import re
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from bench.compare import SYSTEMS, WORKLOADS

LABELS = {"hf-serial": "Hugging Face, one at a time", "hf-batch": "Hugging Face, batched",
          "engine": "Our engine", "vllm": "vLLM"}

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Benchmark progress</title>
<style>
:root{color-scheme:light dark;--line:light-dark(#ddd,#3a3a3a);--soft:light-dark(#666,#a5a5a5);--fill:light-dark(#2563a8,#6ba6e8)}
body{font:16px/1.5 system-ui,sans-serif;max-width:46rem;margin:2.5rem auto;padding:0 1rem}
h1{font-size:1.4rem;margin:0}h2{font-size:1rem;margin:2rem 0 .4rem}p{margin:.3rem 0;color:var(--soft)}
progress{width:100%;height:14px;margin:1rem 0 .3rem;accent-color:var(--fill)}
.wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:.45rem .6rem;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-weight:600}tr.now td:first-child{font-weight:700}
</style>
<h1 id="now">Loading</h1><progress id="bar" max="1" value="0" aria-label="Progress"></progress>
<p id="sub"></p><p id="gpu"></p><p id="err" role="status"></p>
<h2>Output tokens per second, one number per round</h2><div class="wrap"><table id="t"></table></div>
<script>
const $=id=>document.getElementById(id)
function row(cells,tag,cls){const r=document.createElement('tr');if(cls)r.className=cls
  for(const c of cells){const e=document.createElement(tag);e.textContent=c;r.append(e)}return r}
async function tick(){
  try{
    const s=await (await fetch('/status')).json()
    $('now').textContent=s.now;$('bar').max=s.total;$('bar').value=s.done;$('sub').textContent=s.sub
    $('gpu').textContent=s.gpu;$('err').textContent=s.problems
    $('t').replaceChildren(row(['System',...s.columns],'th'),...s.rows.map(r=>row(r.cells,'td',r.now?'now':'')))
    document.title=Math.round(100*s.done/s.total)+'% benchmark'
  }catch{$('err').textContent='Lost contact with the progress page server. The benchmark itself may still be running.'}
}
tick();setInterval(tick,3000)
</script></html>"""


def read(path: str) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read()


def status(args) -> dict:
    columns = [(w, c) for w, (_, systems) in WORKLOADS.items()
               for c in sorted({c for levels in systems.values() for c in levels})]
    results, problems = {}, []
    system = round_ = workload = None
    ended = skipped = 0
    for line in read(args.log).splitlines():
        if m := re.match(r"== round (\d+): (\S+),", line):
            round_, system = int(m[1]), m[2]
            left = sum(len(systems.get(system, [])) for _, systems in WORKLOADS.values())
            workloads = iter([w for w, (_, systems) in WORKLOADS.items() if system in systems])
        elif line.startswith("conc "):
            workload = next(workloads)
        elif m := re.match(r"\s*(\d+)\s+\d+\s+([\d.]+)\s.*client CPU", line):
            results.setdefault((system, workload, int(m[1])), []).append(float(m[2]))
            left -= 1
        elif m := re.match(r"(\S+) FAILED: (.*)", line):
            if m[1] == system:  # it had started, so the log says how far it got
                skipped += left
            problems.append(f"{LABELS[m[1]]}: {m[2]}")
        elif re.match(r"round \d+ exit", line):
            ended += 1

    # Measurements that were stopped will never arrive, so do not wait for them.
    total = args.rounds * sum(len(v) for _, systems in WORKLOADS.values() for v in systems.values()) - skipped
    done = sum(map(len, results.values()))
    gpu = [line.split(", ") for line in read(args.gpu).splitlines()]
    gpu = [g for g in gpu if len(g) == 4]
    elapsed = 0
    if gpu:
        first, last = (datetime.strptime(g[0], "%Y/%m/%d %H:%M:%S.%f") for g in (gpu[0], gpu[-1]))
        elapsed = (last - first).total_seconds() / 60
    finished = ended >= args.rounds
    sub = f"{done} of {total} measurements done, {elapsed:.0f} min so far"
    if not finished and done >= 6:
        sub += f", roughly {elapsed / done * (total - done):.0f} min left"
    rows = [{"now": s == system and not finished, "cells": [LABELS[s]] + [
        ", ".join(f"{x:,.0f}" for x in results.get((s, w, c), [])) or
        (("no result" if finished else "waiting") if c in WORKLOADS[w][1].get(s, []) else "not tested") for w, c in columns]} for s in SYSTEMS]
    return {
        "now": "Finished" if finished else
               f"Round {round_ + 1} of {args.rounds}: {LABELS[system]}" if system else "Starting",
        "done": done, "total": total, "sub": sub, "rows": rows,
        "columns": [f"{c} client{'s' * (c > 1)}{', shared prompt' * (w == 'shared')}" for w, c in columns],
        "gpu": f"GPU {float(gpu[-1][1]):.0f} °C now, {max(float(g[1]) for g in gpu):.0f} °C peak "
               f"(stops at 82), {gpu[-1][2]}" if gpu else "",
        "problems": " / ".join(problems),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--port", type=int, default=8019)
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/status":
                body, kind = json.dumps(status(args)), "application/json"
            elif self.path == "/":
                body, kind = PAGE, "text/html; charset=utf-8"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *a):
            pass

    print(f"http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
