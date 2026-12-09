"""Benchmark one trained model: file size, parameters, CPU latency and approximate memory.

Works on a PyTorch best.pt or an ONNX model.onnx. Run it once per model (a fresh process keeps the memory
numbers clean) and with the same settings for every variant. Each run appends a row to a CSV so report tables
come from recorded numbers.

Example:
    python -m rose_blight.benchmark --model model/rose_binary_224_224_s0/best.pt
    python -m rose_blight.benchmark --model model/rose_binary_224_224_s0/model.onnx
"""
import argparse
import csv
import gc
import os
import time
from datetime import datetime

import numpy as np
import onnxruntime as ort
import psutil
import torch

from .training import load_model

MB = 1e6


def memory_mb():
    """Return the memory currently used by this process in MB (resident set size)."""
    return psutil.Process().memory_info().rss / MB


def load_runner(path, threads):
    """Load a PyTorch (.pt) or ONNX (.onnx) model for single-image inference.

    Args:
        path: path to best.pt or model.onnx.
        threads: number of CPU threads to use.

    Returns:
        (run, x, size, params, param_bytes): run(x) does one inference on the input x; size is the input side
        length; params and param_bytes are the parameter count and memory (None for ONNX).
    """
    if path.endswith(".onnx"):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
        info = session.get_inputs()[0]
        x = np.random.randn(*info.shape).astype(np.float32)  # random input: speed does not depend on the picture

        def run(inp):
            return session.run(None, {info.name: inp})

        return run, x, info.shape[2], None, None

    torch.set_num_threads(threads)
    model, ckpt = load_model(path)
    size = ckpt["img_size"]
    del ckpt  # the checkpoint copy of the weights is not part of the model
    gc.collect()

    def run(inp):
        with torch.no_grad():
            return model(inp)

    params = sum(p.numel() for p in model.parameters())
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    return run, torch.randn(1, 3, size, size), size, params, param_bytes


def time_inference(run, x, runs, warmup):
    """Time single-image inference.

    Args:
        run: function that runs the model on one input.
        x: the input to feed it.
        runs: number of timed runs.
        warmup: untimed runs first (the first calls are slower).

    Returns:
        Array of per-run latencies in milliseconds.
    """
    times = []
    for i in range(warmup + runs):
        start = time.perf_counter()
        run(x)
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def main():
    """Measure one model, print the results and append them to the CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Path to best.pt (PyTorch) or model.onnx.")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 is closer to a low-end phone).")
    ap.add_argument("--runs", type=int, default=100, help="Timed runs.")
    ap.add_argument("--warmup", type=int, default=10, help="Untimed warm-up runs.")
    ap.add_argument("--out", default=os.path.join("model", "benchmarks.csv"), help="CSV to append to.")
    args = ap.parse_args()

    before = memory_mb()  # taken before loading, so imports are not counted
    run, x, size, params, param_bytes = load_runner(args.model, args.threads)
    times = time_inference(run, x, args.runs, args.warmup)
    added = memory_mb() - before  # approximate: includes the model and its activations

    row = {"time": datetime.now().isoformat(timespec="seconds"), "model": args.model, "img_size": size,
           "threads": args.threads, "runs": args.runs,
           "file_mb": round(os.path.getsize(args.model) / MB, 2), "params": params,
           "param_mb": None if param_bytes is None else round(param_bytes / MB, 2),
           "memory_mb": round(added, 1), "mean_ms": round(times.mean(), 2),
           "median_ms": round(float(np.median(times)), 2),
           "p95_ms": round(float(np.percentile(times, 95)), 2),  # 95% of runs were at least this fast
           "max_ms": round(float(times.max()), 2)}  # the single slowest run

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    for key, value in row.items():
        print(f"{key:10s} {value}")


if __name__ == "__main__":
    main()
