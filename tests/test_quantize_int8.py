"""Tests for rose_blight.quantize_int8: calibration reader, scoring, INT8 conversion and the command line."""
import json
import os
import sys

import pytest

from rose_blight import quantize_int8 as Q

from .helpers import SIZE


def load_split(folder):
    """Read split.json of a model folder."""
    return json.loads((folder / "split.json").read_text(encoding="utf-8"))


def test_image_reader_yields_each_image_then_none(exported_run):
    split = load_split(exported_run)
    items = [it for it in split["items"] if it["split"] == "train"][:3]
    reader = Q.ImageReader(split["root"], items, SIZE)
    batches = [reader.get_next() for _ in range(3)]
    assert all(b["image"].shape == (1, 3, SIZE, SIZE) and b["image"].dtype.name == "float32" for b in batches)
    assert reader.get_next() is None


def test_evaluate_scores_an_onnx_model(exported_run):
    split = load_split(exported_run)
    items = [it for it in split["items"] if it["split"] == "test"]
    metrics, preds = Q.evaluate(str(exported_run / "model.onnx"), items, split["root"], SIZE, split["classes"])
    assert len(preds) == len(items) and set(preds) <= {0, 1}
    assert 0.0 <= metrics["accuracy"] <= 1.0 and set(metrics["per_class"]) == set(split["classes"])


def test_describe_prints_size_and_metrics(exported_run, capsys):
    split = load_split(exported_run)
    items = [it for it in split["items"] if it["split"] == "test"]
    metrics, _ = Q.evaluate(str(exported_run / "model.onnx"), items, split["root"], SIZE, split["classes"])
    Q.describe("fp32", str(exported_run / "model.onnx"), metrics)
    out = capsys.readouterr().out
    assert "MB" in out and "macro-F1" in out and "botrytis_blight" in out


@pytest.mark.parametrize("method", ["minmax", "percentile"])
def test_quantize_makes_a_smaller_model(exported_run, tmp_path, method):
    split = load_split(exported_run)
    fp32, int8 = str(exported_run / "model.onnx"), str(tmp_path / "int8.onnx")
    calib = Q.quantize(fp32, int8, split, SIZE, n_calib=4, seed=0, method=method)
    assert os.path.getsize(int8) < os.path.getsize(fp32) * 0.6
    assert not os.path.exists(int8 + ".pre.onnx")  # the temporary file is removed
    assert len(calib) == 4 and all(it["split"] == "train" for it in calib)  # never calibrates on val or test


def test_quantize_calibration_images_depend_on_seed(exported_run, tmp_path):
    split = load_split(exported_run)
    fp32 = str(exported_run / "model.onnx")
    first = Q.quantize(fp32, str(tmp_path / "a.onnx"), split, SIZE, 4, seed=1)
    again = Q.quantize(fp32, str(tmp_path / "b.onnx"), split, SIZE, 4, seed=1)
    assert [it["path"] for it in first] == [it["path"] for it in again]


def test_main_writes_int8_model_and_prints_agreement(run_copy, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["quantize_int8", "--model", str(run_copy), "--calib", "4"])
    Q.main()
    assert (run_copy / "model_int8.onnx").exists() and (run_copy / "test_int8.json").exists()
    out = capsys.readouterr().out
    assert "Predictions agree on" in out and "minmax" in out


def test_main_needs_the_fp32_model_first(run_copy, monkeypatch):
    os.remove(run_copy / "model.onnx")
    monkeypatch.setattr(sys, "argv", ["quantize_int8", "--model", str(run_copy)])
    with pytest.raises(SystemExit):
        Q.main()


def test_quantize_retries_when_the_temporary_file_is_briefly_locked(exported_run, tmp_path, monkeypatch):
    real_remove, calls = os.remove, []

    def flaky_remove(path):
        calls.append(path)
        if len(calls) < 3:
            raise PermissionError("locked")  # what Windows reports while ONNX Runtime still holds the file
        real_remove(path)

    monkeypatch.setattr(os, "remove", flaky_remove)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    int8 = str(tmp_path / "int8.onnx")
    Q.quantize(str(exported_run / "model.onnx"), int8, load_split(exported_run), SIZE, n_calib=4)
    assert len(calls) == 3 and not os.path.exists(int8 + ".pre.onnx")


def test_quantize_gives_up_when_the_file_stays_locked(exported_run, tmp_path, monkeypatch):
    def always_locked(path):
        raise PermissionError("locked")

    monkeypatch.setattr(os, "remove", always_locked)
    monkeypatch.setattr(Q.time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        Q.quantize(str(exported_run / "model.onnx"), str(tmp_path / "int8.onnx"), load_split(exported_run),
                   SIZE, n_calib=4)
