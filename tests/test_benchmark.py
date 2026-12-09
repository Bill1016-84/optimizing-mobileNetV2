"""Tests for rose_blight.benchmark: timing, loading PyTorch and ONNX models, and the CSV row."""
import csv
import sys

import numpy as np
import torch

from rose_blight import benchmark as B
from rose_blight.training import build_model

from .helpers import SIZE


def test_time_inference_counts_only_timed_runs():
    calls = []
    times = B.time_inference(lambda x: calls.append(1), x=None, runs=5, warmup=2)
    assert len(calls) == 7 and len(times) == 5 and (times >= 0).all()


def test_memory_mb_is_positive():
    assert B.memory_mb() > 0


def test_load_runner_pytorch(trained_run):
    run, x, size, params, param_bytes = B.load_runner(str(trained_run / "best.pt"), threads=1)
    expected = sum(p.numel() for p in build_model(2, pretrained=False).parameters())
    assert size == SIZE and params == expected and param_bytes == expected * 4  # float32 weights
    assert tuple(run(x).shape) == (1, 2)


def test_load_runner_onnx(exported_run):
    run, x, size, params, param_bytes = B.load_runner(str(exported_run / "model.onnx"), threads=1)
    assert size == SIZE and params is None and param_bytes is None
    assert run(x)[0].shape == (1, 2)


def test_main_appends_one_csv_row_per_run(exported_run, tmp_path, monkeypatch):
    out = tmp_path / "bench" / "benchmarks.csv"
    for name in ("best.pt", "model.onnx"):
        monkeypatch.setattr(sys, "argv", ["benchmark", "--model", str(exported_run / name), "--runs", "5",
                                          "--warmup", "1", "--out", str(out)])
        B.main()
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["params"] and rows[1]["params"] == ""  # ONNX has no parameter count
    for row in rows:
        assert float(row["file_mb"]) > 0 and int(row["runs"]) == 5
        assert float(row["median_ms"]) <= float(row["p95_ms"]) <= float(row["max_ms"])
