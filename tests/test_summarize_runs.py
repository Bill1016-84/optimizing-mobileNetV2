"""Tests for rose_blight.summarize_runs: reading test.json files and printing mean, std and range."""
import json
import sys

import pytest

from rose_blight import summarize_runs as S


def fake_run(folder, macro_f1, blight_recall):
    """Write a minimal test.json into folder."""
    folder.mkdir(parents=True)
    test = {"accuracy": macro_f1 + 0.05, "macro_f1": macro_f1,
            "per_class": {"botrytis_blight": {"recall": blight_recall}, "healthy": {"recall": 0.9}}}
    (folder / "test.json").write_text(json.dumps(test), encoding="utf-8")


def test_load_metrics(tmp_path):
    fake_run(tmp_path / "run", 0.8, 0.7)
    assert S.load_metrics(str(tmp_path / "run")) == pytest.approx(
        {"accuracy": 0.85, "macro_f1": 0.8, "recall_botrytis_blight": 0.7, "recall_healthy": 0.9})


def test_main_prints_mean_std_min_max(tmp_path, monkeypatch, capsys):
    for i, f1 in enumerate((0.7, 0.8, 0.9)):
        fake_run(tmp_path / f"run_s{i}", f1, 0.5)
    monkeypatch.setattr(sys, "argv", ["summarize_runs", str(tmp_path / "run_s*")])
    S.main()
    out = capsys.readouterr().out
    line = next(l for l in out.splitlines() if l.startswith("macro_f1"))
    assert "3 runs" in out and "mean 0.8000" in line and "std 0.1000" in line  # sample std of 0.7, 0.8, 0.9
    assert "min 0.7000" in line and "max 0.9000" in line


def test_main_single_run_has_no_std(tmp_path, monkeypatch, capsys):
    fake_run(tmp_path / "only", 0.8, 0.5)
    monkeypatch.setattr(sys, "argv", ["summarize_runs", str(tmp_path / "only")])
    S.main()
    assert "std nan" in capsys.readouterr().out


def test_main_without_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["summarize_runs", str(tmp_path / "nothing*")])
    with pytest.raises(SystemExit):
        S.main()


def test_main_reads_another_result_file(tmp_path, monkeypatch, capsys):
    for i, f1 in enumerate((0.6, 0.8)):
        fake_run(tmp_path / f"run_s{i}", 0.1, 0.5)  # test.json: must be ignored
        (tmp_path / f"run_s{i}" / "test_qat_int8.json").write_text(
            json.dumps({"accuracy": f1, "macro_f1": f1, "per_class": {"healthy": {"recall": f1}}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["summarize_runs", str(tmp_path / "run_s*"), "--file", "test_qat_int8.json"])
    S.main()
    line = next(l for l in capsys.readouterr().out.splitlines() if l.startswith("macro_f1"))
    assert "mean 0.7000" in line
