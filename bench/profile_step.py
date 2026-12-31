"""Where one decode step spends its time.

    python -m bench.profile_step [--batch 1 16 64] [--past 300]

    step      wall time of Engine.step()
    launch    part of that spent in Python and PyTorch launching GPU work, before
              the wait for the result
    GPU       time the GPU needs for the same work with nothing to wait for
    launches  GPU kernels launched per step (Linux only)

GPU is measured by queueing a long job first, so that the work lines up behind it and
then runs without gaps. This avoids CUPTI, whose kernel timings are missing from
PyTorch's Windows builds and came back empty under WSL. A whole step has more launches
than the GPU's queue holds, so the layers are timed in four sections and added up. "lined
up" counts the steps where that worked: the long job was still running when each
section's last launch was made. Only those are used.
"""
import argparse
import random
import statistics as st
import time

import torch
from torch.profiler import ProfilerActivity, profile, supported_activities

from bench.gpu_guard import wait_until_cool
from engine import engine as engine_module
from engine.engine import DEFAULT_MODEL, Engine, Sequence
from engine.sampling import SamplingParams


def fill(engine: Engine, batch: int, past: int) -> None:
    """Start `batch` requests with prompts of about `past` tokens, all different lengths."""
    rng = random.Random(batch)
    for _ in range(batch):
        ids = [rng.randrange(1000, 50000) for _ in range(rng.randint(past // 2, past * 3 // 2))]
        engine.start(Sequence(ids, SamplingParams(max_tokens=500, temperature=0, ignore_eos=True)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64])
    ap.add_argument("--past", type=int, default=300)
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    engine = Engine(args.model)

    big = torch.randn(3584, 3584, device="cuda")
    layers = engine.model.layers
    sections = []  # [start event, end event, lined up]
    blocking = False
    launched = 0.0

    def mark():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end_section():
        if sections and sections[-1][1] is None:
            sections[-1][1] = mark()
            sections[-1][2] = not sections[-1][0].query()

    def start_section(*_):
        if blocking:
            end_section()
            torch.cuda.synchronize()  # empty the queue
            torch.mm(big, big)
            sections.append([mark(), None, False])
    for i in range(0, len(layers), len(layers) // 4):
        layers[i].register_forward_pre_hook(start_section)

    # sample() begins once the whole forward pass has been launched, then waits for the GPU.
    real_sample = engine_module.sample

    def timed_sample(*a):
        nonlocal launched
        launched = time.perf_counter()
        end_section()
        return real_sample(*a)
    engine_module.sample = timed_sample

    print(f"{'batch':>5} {'step ms':>8} {'launch ms':>10} {'GPU ms':>7} {'GPU/step':>9} {'lined up':>9} {'launches':>9}")
    for batch in args.batch:
        wait_until_cool(75, timeout=20)
        blocking = False
        fill(engine, batch, args.past)
        for _ in range(5):
            engine.step()
        walls, launches, gpu = [], [], []
        for _ in range(args.steps):
            t = time.perf_counter()
            engine.step()
            walls.append((time.perf_counter() - t) * 1e3)
            launches.append((launched - t) * 1e3)

        blocking = True
        for _ in range(4):
            sections.clear()
            engine.step()
            if all(ok for _, _, ok in sections):
                gpu.append(sum(start.elapsed_time(end) for start, end, _ in sections))
        sections.clear()
        blocking = False

        count = "n/a"
        if ProfilerActivity.CUDA in supported_activities():
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                engine.step()
            count = sum(e.name() == "cudaLaunchKernel" for e in prof.profiler.kineto_results.events())
        for seq in list(engine.running):
            engine.remove(seq)

        wall, busy = st.median(walls), st.median(gpu) if gpu else float("nan")
        print(f"{batch:>5} {wall:>8.1f} {st.median(launches):>10.1f} {busy:>7.1f} {busy / wall:>9.0%} "
              f"{len(gpu):>6}/4 {count:>9}", flush=True)


if __name__ == "__main__":
    main()
