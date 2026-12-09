"""Tests for rose_blight.analyze_failures: image statistics, predictions and the per-image CSV."""
import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from rose_blight import analyze_failures as A
from rose_blight.training import load_model

from .helpers import SIZE


def checkerboard(path, blur=False):
    """Save a 64x64 black and white checkerboard (optionally blurred)."""
    cells = (np.indices((64, 64)).sum(axis=0) // 4 % 2 * 255).astype(np.uint8)
    img = Image.fromarray(cells, "L").convert("RGB")
    img.filter(ImageFilter.GaussianBlur(3)).save(path) if blur else img.save(path)


def test_image_stats_flat_image(tmp_path):
    Image.new("RGB", (40, 40), (100, 100, 100)).save(tmp_path / "flat.png")
    brightness, sharpness = A.image_stats(str(tmp_path / "flat.png"), 32)
    assert brightness == pytest.approx(100, abs=1) and sharpness == pytest.approx(0, abs=1e-6)


def test_image_stats_blur_lowers_sharpness(tmp_path):
    checkerboard(tmp_path / "sharp.png")
    checkerboard(tmp_path / "soft.png", blur=True)
    sharp = A.image_stats(str(tmp_path / "sharp.png"), 64)[1]
    soft = A.image_stats(str(tmp_path / "soft.png"), 64)[1]
    assert sharp > soft > 0


def test_mean_of():
    assert A.mean_of([{"x": 1.0}, {"x": 3.0}], "x") == 2.0
    assert np.isnan(A.mean_of([], "x"))


def test_predict_returns_class_and_confidence_per_item(trained_run):
    model, ckpt = load_model(str(trained_run / "best.pt"))
    split = json.loads((trained_run / "split.json").read_text(encoding="utf-8"))
    items = [it for it in split["items"] if it["split"] == "test"]
    preds, confs = A.predict(model, items, split["root"], SIZE, torch.device("cpu"))
    assert len(preds) == len(confs) == len(items) and set(preds) <= {0, 1}
    assert all(0.5 <= c <= 1.0 for c in confs)  # the top of two probabilities is at least one half


def test_main_writes_predictions_csv(run_copy, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["analyze_failures", "--model", str(run_copy), "--device", "cpu", "--top", "3"])
    A.main()
    rows = list(csv.DictReader((run_copy / "test_predictions.csv").open(encoding="utf-8")))
    split = json.loads((run_copy / "split.json").read_text(encoding="utf-8"))
    assert len(rows) == sum(it["split"] == "test" for it in split["items"])
    assert {"path", "true", "pred", "correct", "confidence", "brightness", "sharpness"} <= set(rows[0])
    out = capsys.readouterr().out
    assert "correct" in out and "Mean brightness" in out and "Mean sharpness" in out
