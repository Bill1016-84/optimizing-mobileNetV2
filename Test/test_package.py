"""Tests that the repository is a proper package: importable, versioned, every module has a command line."""
import importlib

import pytest

import Modules

MODULES = ["training", "resize_images", "analyze_failures", "benchmark", "export_onnx", "quantize_int8", "qat",
           "summarize_runs", "quality_grid", "simulate_limits"]


def test_package_has_a_version_and_docstring():
    assert Modules.__version__ and Modules.__doc__


@pytest.mark.parametrize("name", MODULES)
def test_every_module_imports_and_has_main(name):
    module = importlib.import_module(f"Modules.{name}")
    assert callable(module.main) and module.__doc__


def test_package_docstring_lists_every_module():
    for name in MODULES:
        assert name in Modules.__doc__
