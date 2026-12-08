"""Runs inside an AiiDA job process group; enforces the attempt deadline."""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def terminate_tree(pid: int, grace: float = 15) -> None:
    import psutil
    try:
        parent = psutil.Process(pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        return
    for process in reversed(processes):
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=grace)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)


def process_tree_rss_bytes(pid: int) -> int:
    """Sum engine/MPI tree RSS; shared pages may be counted more than once."""
    import psutil
    try:
        parent = psutil.Process(pid)
        processes = [parent, *parent.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for process in processes:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    executable = Path(spec["executable"])
    if not executable.is_absolute() or not executable.is_file():
        raise ValueError("Engine executable must be an existing absolute path")
    ranks = int(spec.get("mpi_ranks", 1))
    threads = int(spec.get("omp_threads", 1))
    if ranks < 1 or threads < 1 or ranks * threads > 12:
        raise ValueError("Invalid CPU allocation")
    memory_limit_gb = float(spec.get("memory_limit_gb", 28))
    if not math.isfinite(memory_limit_gb) or not 0 < memory_limit_gb <= 28:
        raise ValueError("Engine tree memory ceiling must be positive and at most 28GiB")
    memory_limit_bytes = memory_limit_gb * 1024 ** 3
    command = [str(executable), *spec.get("args", [])]
    if ranks > 1:
        command = ["mpirun", "-np", str(ranks), *command]
    environment = {**os.environ, "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": "1"}
    started = time.monotonic()
    stop_requested = False

    def signal_handler(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    input_stream = open(spec["stdin"], "rb") if spec.get("stdin") else subprocess.DEVNULL
    process = None
    timed_out = False
    memory_exceeded = False
    peak_rss_bytes = 0
    last_memory_sample = started - .5
    try:
        # Stay in AiiDA's process group so its cancellation can reach all engine ranks.
        process = subprocess.Popen(command, stdin=input_stream, env=environment,
                                   start_new_session=False)
        while process.poll() is None:
            now = time.monotonic()
            timed_out = now - started >= float(spec["timeout_seconds"])
            if now - last_memory_sample >= .5:
                peak_rss_bytes = max(peak_rss_bytes, process_tree_rss_bytes(process.pid))
                memory_exceeded = peak_rss_bytes > memory_limit_bytes
                last_memory_sample = now
            if timed_out or stop_requested or memory_exceeded:
                terminate_tree(process.pid)
                break
            time.sleep(0.2)
        returncode = process.wait(timeout=10)
    finally:
        if hasattr(input_stream, "close"):
            input_stream.close()
        if process is not None and process.poll() is None:
            terminate_tree(process.pid, grace=2)
    result = {
        "returncode": returncode, "timed_out": timed_out, "cancelled": stop_requested,
        "memory_exceeded": memory_exceeded, "peak_memory_rss_sum_gb": peak_rss_bytes / 1024 ** 3,
        "memory_limit_gb": memory_limit_gb, "memory_sample_interval_seconds": .5,
        "memory_measurement": "RSS sum of the spawned engine/MPI process tree; shared pages can be counted repeatedly; GiB; sampled protection, not OS hard isolation",
        "elapsed_seconds": time.monotonic() - started, "mpi_ranks": ranks,
        "omp_threads": threads, "executable": str(executable),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip() if sys.platform == "linux" else None,
    }
    temporary = Path("watchdog_result.json.tmp")
    temporary.write_text(json.dumps(result), encoding="utf-8")
    temporary.replace("watchdog_result.json")
    if memory_exceeded:
        return 137
    return 124 if timed_out else (130 if stop_requested else (128 - returncode if returncode < 0 else returncode))


if __name__ == "__main__":
    raise SystemExit(main())
