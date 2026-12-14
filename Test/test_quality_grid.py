"""Tests for Modules.quality_grid: scoring a dataset, captions, the grid picture and the command line."""
import csv
import sys

import pytest

from Modules import quality_grid as Q


def test_score_images_gives_every_measure(tiny_dataset):
    rows = Q.score_images(tiny_dataset, 32)
    assert len(rows) == 60 and {r["class"] for r in rows} == {"healthy", "botrytis_blight"}
    assert all(set(Q.MEASURES) <= set(r) for r in rows)
    assert all(0 < r["leaf_fraction"] < 1 for r in rows)


def test_caption_has_score_class_and_time():
    row = {"path": "Healthy/no_bg_IMG_20241110_205204.png", "class": "healthy", "sharpness": 12.345}
    assert Q.caption(row, "sharpness") == "sharpness 12.3\nhealthy 20241110_205204"


def test_make_grid_size(tiny_dataset):
    rows = Q.score_images(tiny_dataset, 32)[:7]
    grid = Q.make_grid(tiny_dataset, rows, "brightness", thumb=40, cols=3)
    assert grid.size == (3 * 40, 3 * (40 + Q.CAPTION_HEIGHT))  # 7 pictures at 3 per line need 3 lines


def test_main_writes_csv_and_two_grids_per_measure(tiny_dataset, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["quality_grid", "--data", tiny_dataset, "--out", str(tmp_path), "--size", "32",
                                      "--n", "6", "--cols", "3", "--thumb", "32"])
    Q.main()
    rows = list(csv.DictReader((tmp_path / "scores.csv").open(encoding="utf-8")))
    assert len(rows) == 60
    for measure in Q.MEASURES:
        assert (tmp_path / f"{measure}_lowest.png").exists() and (tmp_path / f"{measure}_highest.png").exists()
    assert "Scored 60 images" in capsys.readouterr().out


def test_main_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["quality_grid", "--data", str(tmp_path / "nope")])
    with pytest.raises(SystemExit):
        Q.main()
