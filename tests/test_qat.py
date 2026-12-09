"""Tests for rose_blight.qat: fake-quantize settings, one QAT epoch, fp32 export with BatchNorm folded, full run."""
import json
import sys

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.ao.quantization import QConfigMapping
from torch.ao.quantization.quantize_fx import prepare_qat_fx

from rose_blight import qat as Q
from rose_blight.training import build_model, make_loader

from .helpers import SIZE


def prepared_model():
    """A random-weight MobileNetV2 prepared for QAT, plus the plain model it was made from."""
    plain = build_model(2, pretrained=False).eval()
    import copy
    prepared = prepare_qat_fx(copy.deepcopy(plain).train(), Q.qat_config(), (torch.randn(1, 3, SIZE, SIZE),))
    return plain, prepared


def test_qat_config_is_a_qconfig_mapping():
    assert isinstance(Q.qat_config(), QConfigMapping)


def test_export_fp32_matches_the_original_model(tmp_path):
    plain, prepared = prepared_model()
    path = str(tmp_path / "qat.onnx")
    Q.export_fp32(prepared, SIZE, path)  # fake quantization off and BatchNorm folded, so it must match
    x = np.random.randn(1, 3, SIZE, SIZE).astype(np.float32)
    got = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"image": x})[0]
    with torch.no_grad():
        want = plain(torch.from_numpy(x)).numpy()
    assert np.allclose(got, want, atol=1e-4)


def test_train_epoch_returns_a_finite_loss(trained_run):
    _, prepared = prepared_model()
    split = json.loads((trained_run / "split.json").read_text(encoding="utf-8"))
    loader = make_loader(split, "train", SIZE, batch_size=8, workers=0)
    optimizer = torch.optim.AdamW(prepared.parameters(), lr=1e-5)
    loss = Q.train_epoch(prepared, loader, optimizer, nn.CrossEntropyLoss(), torch.device("cpu"))
    assert np.isfinite(loss) and loss > 0


def test_main_writes_qat_outputs(run_copy, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["qat", "--model", str(run_copy), "--epochs", "1", "--batch-size", "8",
                                      "--calib", "4", "--workers", "0", "--device", "cpu"])
    Q.main()
    for name in ("model_qat.onnx", "model_qat_int8.onnx", "test_qat_int8.json", "qat.json"):
        assert (run_copy / name).exists()
    info = json.loads((run_copy / "qat.json").read_text(encoding="utf-8"))
    assert len(info["history"]) == 1 and len(info["bias_shift"]) == 2  # the run used --tune-bias
    assert "QAT took" in capsys.readouterr().out


def test_main_control_run_writes_ctrl_files_and_leaves_qat_files_alone(run_copy, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["qat", "--model", str(run_copy), "--epochs", "1", "--batch-size", "8",
                                      "--calib", "4", "--workers", "0", "--device", "cpu", "--no-fake-quant"])
    Q.main()
    for name in ("model_ctrl.onnx", "model_ctrl_int8.onnx", "test_ctrl_int8.json", "ctrl.json"):
        assert (run_copy / name).exists()
    assert not (run_copy / "model_qat_int8.onnx").exists()  # a control run never overwrites QAT results
    assert json.loads((run_copy / "ctrl.json").read_text(encoding="utf-8"))["args"]["no_fake_quant"] is True
    assert "Control (no fake quantization) took" in capsys.readouterr().out


def test_control_run_has_fake_quantization_switched_off(run_copy, monkeypatch):
    from torch.ao.quantization import FakeQuantize
    seen = []
    real_train_epoch = Q.train_epoch

    def spy(model, *args, **kwargs):
        seen.append({m.fake_quant_enabled.item() for m in model.modules() if isinstance(m, FakeQuantize)})
        return real_train_epoch(model, *args, **kwargs)

    monkeypatch.setattr(Q, "train_epoch", spy)
    monkeypatch.setattr(sys, "argv", ["qat", "--model", str(run_copy), "--epochs", "1", "--batch-size", "8",
                                      "--calib", "4", "--workers", "0", "--device", "cpu", "--no-fake-quant"])
    Q.main()
    assert seen == [{0}]  # every FakeQuantize module was off during training
