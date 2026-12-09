"""Shared fixtures: one tiny dataset and one tiny trained run, built once per test session."""
import shutil
import sys

import pytest

from rose_blight import export_onnx, training

from .helpers import SIZE, build_tiny_dataset


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """Path of a synthetic dataset with 40 healthy and 20 blight images."""
    return build_tiny_dataset(tmp_path_factory.mktemp("data") / "rose")


@pytest.fixture(scope="session")
def trained_run(tiny_dataset, tmp_path_factory):
    """Model folder from a real (tiny) run of training.main: 1 + 1 epochs, class weights and score shift on.

    The pretrained weights are replaced by random ones so nothing is downloaded.
    """
    out = tmp_path_factory.mktemp("runs") / "run"
    real_build = training.build_model
    argv = ["training", "--data", tiny_dataset, "--out", str(out), "--img-size", str(SIZE), "--batch-size", "8",
            "--epochs-head", "1", "--epochs-ft", "1", "--workers", "0", "--device", "cpu",
            "--class-weights", "--tune-bias"]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(training, "build_model",
                   lambda n, pretrained=True, dropout=0.2: real_build(n, pretrained=False, dropout=dropout))
        mp.setattr(sys, "argv", argv)
        training.main()
    return out


@pytest.fixture(scope="session")
def exported_run(trained_run, tmp_path_factory):
    """A copy of the trained run's folder with model.onnx written next to best.pt."""
    folder = tmp_path_factory.mktemp("exported") / "run"
    shutil.copytree(trained_run, folder)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sys, "argv", ["export_onnx", "--model", str(folder)])
        export_onnx.main()
    return folder


@pytest.fixture
def run_copy(exported_run, tmp_path):
    """A fresh copy of the exported run folder, for tests that write files into it."""
    folder = tmp_path / "run"
    shutil.copytree(exported_run, folder)
    return folder
