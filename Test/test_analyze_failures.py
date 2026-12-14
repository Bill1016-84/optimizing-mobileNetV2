"""Tests for Modules.analyze_failures: image statistics, predictions and the per-image CSV."""
import csv
import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image, ImageFilter

from Modules import analyze_failures as A
from Modules.training import load_model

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


def leaf_on_black(path, side, value=120):
    """Save a 64x64 black image with a centred square 'leaf' of the given side and a 4-pixel checker texture."""
    gray = np.zeros((64, 64), dtype=np.uint8)
    lo = (64 - side) // 2
    texture = (np.indices((side, side)).sum(axis=0) // 4 % 2 * 40).astype(np.uint8)
    gray[lo:lo + side, lo:lo + side] = value + texture
    Image.fromarray(gray, "L").convert("RGB").save(path)


def test_leaf_stats_do_not_depend_on_leaf_size(tmp_path):
    leaf_on_black(tmp_path / "small.png", 16)
    leaf_on_black(tmp_path / "large.png", 48)
    small_whole = A.image_stats(str(tmp_path / "small.png"), 64)
    large_whole = A.image_stats(str(tmp_path / "large.png"), 64)
    small = A.leaf_stats(str(tmp_path / "small.png"), 64)
    large = A.leaf_stats(str(tmp_path / "large.png"), 64)
    assert small[0] == pytest.approx(16 * 16 / 64 ** 2) and large[0] == pytest.approx(48 * 48 / 64 ** 2)
    assert large_whole[0] > 5 * small_whole[0]  # whole-image brightness follows the leaf size ...
    assert small[1] == pytest.approx(large[1], rel=0.05)  # ... leaf brightness does not
    assert small[2] == pytest.approx(large[2], rel=0.35)  # same texture, similar leaf sharpness


def test_leaf_stats_ignore_the_outline_and_handle_empty_images(tmp_path):
    flat = np.zeros((64, 64), dtype=np.uint8)
    flat[16:48, 16:48] = 200  # untextured leaf: the only edges are its outline
    Image.fromarray(flat, "L").convert("RGB").save(tmp_path / "flat.png")
    assert A.image_stats(str(tmp_path / "flat.png"), 64)[1] > 100
    assert A.leaf_stats(str(tmp_path / "flat.png"), 64)[2] == pytest.approx(0, abs=1e-6)

    Image.new("RGB", (64, 64), (0, 0, 0)).save(tmp_path / "black.png")
    fraction, brightness, sharpness = A.leaf_stats(str(tmp_path / "black.png"), 64)
    assert fraction == 0 and np.isnan(brightness) and np.isnan(sharpness)
