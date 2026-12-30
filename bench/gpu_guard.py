"""Keep long GPU runs from overheating a laptop.

    python -m bench.gpu_guard [--max-temp 82] [--cool-to 70] -- python -m pytest

waits for the GPU to cool, runs the command, and kills it (and its children) if
the GPU gets too hot. Exit code 99 means it was killed. wait_until_cool() can
also be called between pieces of work.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def temperature() -> float:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    return float(out.stdout.split()[0])


def wait_until_cool(target: int = 70, timeout: float = 90) -> float:
    """Wait for `target` degrees C, or `timeout` seconds; return the temperature."""
    deadline = time.monotonic() + timeout
    while (t := temperature()) > target and time.monotonic() < deadline:
        time.sleep(1)
    return t


def kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        os.killpg(proc.pid, signal.SIGKILL)
    proc.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-temp", type=int, default=82)
    ap.add_argument("--cool-to", type=int, default=70, help="temperature to wait for before starting")
    ap.add_argument("command", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        ap.error("no command given")
    # Windows cannot launch a relative path written with forward slashes.
    if os.path.exists(command[0]):
        command[0] = os.path.abspath(command[0])
    start = wait_until_cool(args.cool_to, timeout=240)
    proc = subprocess.Popen(command, start_new_session=os.name != "nt")
    peak = start
    try:
        while proc.poll() is None:
            t = temperature()  # if this fails we are blind, so the run ends too
            peak = max(peak, t)
            if t >= args.max_temp:
                print(f"[guard] GPU at {t:.0f} C, stopping the run", file=sys.stderr, flush=True)
                kill_tree(proc)
                sys.exit(99)
            time.sleep(1)
    finally:
        if proc.poll() is None:
            kill_tree(proc)
    print(f"[guard] start {start:.0f} C, peak {peak:.0f} C", file=sys.stderr)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
