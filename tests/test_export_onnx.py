"""Tests for rose_blight.export_onnx: valid ONNX file, agreement with PyTorch, and a stored score shift surviving."""
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

from rose_blight import export_onnx as E
from rose_blight.training import load_model

from .helpers import SIZE


def test_export_writes_a_valid_onnx_file(exported_run):
    model = onnx.load(str(exported_run / "model.onnx"))
    onnx.checker.check_model(model)
    shape = [d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    assert model.graph.input[0].name == "image" and shape == [1, 3, SIZE, SIZE]


def test_compare_reports_full_agreement(exported_run):
    model, ckpt = load_model(str(exported_run / "best.pt"))
    split = json.loads((exported_run / "split.json").read_text(encoding="utf-8"))
    session = ort.InferenceSession(str(exported_run / "model.onnx"), providers=["CPUExecutionProvider"])
    items = [it for it in split["items"] if it["split"] == "test"]
    agreement, max_diff = E.compare(model, session, items, split["root"], ckpt["img_size"])
    assert agreement == 1.0 and max_diff < 1e-3


def test_stored_score_shift_survives_export(tmp_path):
    from rose_blight.training import build_model
    model = build_model(2, pretrained=False).eval()
    model.classifier[1].bias.data += torch.tensor([50.0, 0.0])  # what --tune-bias stores in the last layer
    path = str(tmp_path / "shifted.onnx")
    E.export(model, SIZE, path)
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for _ in range(5):
        x = np.random.randn(1, 3, SIZE, SIZE).astype(np.float32)
        assert session.run(None, {"image": x})[0].argmax() == 0  # the shifted class wins on every input


def test_main_prints_agreement(run_copy, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["export_onnx", "--model", str(run_copy)])
    E.main()
    assert "predictions agree on 100.0%" in capsys.readouterr().out
