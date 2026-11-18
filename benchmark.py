"""Benchmark one trained model: file size, parameters, CPU latency and approximate memory.

Run it once per model (a fresh process keeps the memory numbers clean) and with the same settings for every
variant. Each run appends a row to a CSV so report tables come from recorded numbers.

Example:
    python benchmark.py --model model/rose_binary_224_224_s0/best.pt
"""
import argparse
import csv
import gc
import os
import time
from datetime import datetime

import numpy as np
import psutil
import torch

from training import load_model

MB = 1e6


def memory_mb():
    """Return the memory currently used by this process in MB (resident set size)."""
    return psutil.Process().memory_info().rss / MB


def time_inference(model, size, runs, warmup):
    """Time single-image inference.

    Args:
        model: model in eval mode.
        size: input side length in pixels.
        runs: number of timed runs.
        warmup: untimed runs first (the first calls are slower).

    Returns:
        Array of per-run latencies in milliseconds.
    """
    x = torch.randn(1, 3, size, size)  # random input: speed does not depend on the picture
    times = []
    with torch.no_grad():
        for i in range(warmup + runs):
            start = time.perf_counter()
            model(x)
            if i >= warmup:
                times.append((time.perf_counter() - start) * 1000)
    return np.array(times)


def main():
    """Measure one model, print the results and append them to the CSV."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Path to best.pt written by training.py.")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 is closer to a low-end phone).")
    ap.add_argument("--runs", type=int, default=100, help="Timed runs.")
    ap.add_argument("--warmup", type=int, default=10, help="Untimed warm-up runs.")
    ap.add_argument("--out", default=os.path.join("model", "benchmarks.csv"), help="CSV to append to.")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    before = memory_mb()  # taken before loading, so imports are not counted
    model, ckpt = load_model(args.model)
    size = ckpt["img_size"]
    del ckpt  # the checkpoint copy of the weights is not part of the model
    gc.collect()
    times = time_inference(model, size, args.runs, args.warmup)
    added = memory_mb() - before  # approximate: includes the model and its activations

    params = sum(p.numel() for p in model.parameters())
    row = {"time": datetime.now().isoformat(timespec="seconds"), "model": args.model, "img_size": size,
           "threads": args.threads, "runs": args.runs,
           "file_mb": round(os.path.getsize(args.model) / MB, 2), "params": params,
           "param_mb": round(sum(p.numel() * p.element_size() for p in model.parameters()) / MB, 2),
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
