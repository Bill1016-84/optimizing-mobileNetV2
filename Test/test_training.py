"""Tests for Modules.training: scanning, grouped split, transforms, model setup, metrics and a tiny full run."""
import json
import os
import random
import shutil
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from Modules import training as T

from .helpers import SIZE


def touch(path, value=0):
    """Write a small RGB image whose pixels are all `value` (different values give different file bytes)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", (4, 4), (value, value, value)).save(path)


def records_for(root):
    """Scan a folder the way build_split does and return the (path, label) records."""
    return T.scan_images(str(root), T.find_class_dirs(str(root)))


# ---------------------------------------------------------------- dataset scan

def test_class_name():
    assert T.class_name("Rose Mosaic Virus") == "rose_mosaic_virus"
    assert T.class_name("botrytis blight") == "botrytis_blight"


def test_is_image():
    assert T.is_image("a.JPG") and T.is_image("b.png")
    assert not T.is_image("notes.txt")


def test_find_class_dirs_skips_hidden_and_empty(tmp_path):
    for folder in ("Healthy", "botrytis blight", ".hidden", "__MACOSX"):
        touch(str(tmp_path / folder / "a.jpg"))
    (tmp_path / "empty").mkdir()
    assert list(T.find_class_dirs(str(tmp_path))) == ["botrytis_blight", "healthy"]


def test_find_class_dirs_name_clash(tmp_path):
    touch(str(tmp_path / "Rose Leaf" / "a.jpg"))
    touch(str(tmp_path / "rose_leaf" / "a.jpg"))
    with pytest.raises(SystemExit):
        T.find_class_dirs(str(tmp_path))


def test_scan_images_uses_posix_paths_and_sorted_labels(tmp_path):
    touch(str(tmp_path / "Healthy" / "b.jpg"), 1)
    touch(str(tmp_path / "Healthy" / "a.jpg"), 2)
    touch(str(tmp_path / "botrytis blight" / "c.jpg"), 3)
    assert records_for(tmp_path) == [("botrytis blight/c.jpg", 0), ("Healthy/a.jpg", 1), ("Healthy/b.jpg", 1)]


# ---------------------------------------------------------------- grouped split

def test_group_images_by_stem(tmp_path):
    touch(str(tmp_path / "A" / "leaf_a.jpg"), 10)
    touch(str(tmp_path / "A" / "leaf_a_aug3.jpg"), 20)  # augmented copy of leaf_a
    touch(str(tmp_path / "A" / "leaf_b.jpg"), 30)
    touch(str(tmp_path / "B" / "x.jpg"), 40)
    records = records_for(tmp_path)
    groups = T.group_images(str(tmp_path), records)
    by_name = {rel: g for (rel, _), g in zip(records, groups)}
    assert by_name["A/leaf_a.jpg"] == by_name["A/leaf_a_aug3.jpg"]
    assert len(set(groups)) == 3


def test_group_images_by_identical_bytes(tmp_path):
    touch(str(tmp_path / "A" / "one.jpg"), 10)
    shutil.copy(tmp_path / "A" / "one.jpg", tmp_path / "A" / "two.jpg")
    touch(str(tmp_path / "A" / "three.jpg"), 99)
    touch(str(tmp_path / "B" / "x.jpg"), 50)
    records = records_for(tmp_path)
    by_name = {rel: g for (rel, _), g in zip(records, T.group_images(str(tmp_path), records))}
    assert by_name["A/one.jpg"] == by_name["A/two.jpg"] != by_name["A/three.jpg"]


def make_timed_folder(tmp_path):
    """Four photos: two 2 s apart, then a pair 8 s later that are 1 s apart and in different classes."""
    touch(str(tmp_path / "A" / "IMG_20241101_100000.jpg"), 10)
    touch(str(tmp_path / "A" / "IMG_20241101_100002.jpg"), 20)
    touch(str(tmp_path / "A" / "IMG_20241101_100010.jpg"), 30)
    touch(str(tmp_path / "B" / "IMG_20241101_100011.jpg"), 40)
    return records_for(tmp_path)


@pytest.mark.parametrize("gap, expected_groups", [(0, 4), (1, 3), (2, 2)])
def test_group_gap_links_photos_close_in_time(tmp_path, gap, expected_groups):
    records = make_timed_folder(tmp_path)
    assert len(set(T.group_images(str(tmp_path), records, group_gap=gap))) == expected_groups


def test_group_gap_links_across_classes(tmp_path):
    records = make_timed_folder(tmp_path)
    by_name = {rel: g for (rel, _), g in zip(records, T.group_images(str(tmp_path), records, group_gap=2))}
    assert by_name["A/IMG_20241101_100010.jpg"] == by_name["B/IMG_20241101_100011.jpg"]


def test_group_gap_needs_timestamps(tmp_path):
    touch(str(tmp_path / "A" / "plain.jpg"), 1)
    touch(str(tmp_path / "B" / "other.jpg"), 2)
    with pytest.raises(SystemExit):
        T.group_images(str(tmp_path), records_for(tmp_path), group_gap=2)


def test_stratified_group_split_keeps_groups_whole():
    records = [(f"f{i}.jpg", i // 2 % 2) for i in range(60)]
    groups = [i // 2 for i in range(60)]  # 30 groups of 2, each with one label
    splits = T.stratified_group_split(records, groups, np.array([0.7, 0.15, 0.15]), seed=0)
    for g in set(groups):
        assert len({s for s, gg in zip(splits, groups) if gg == g}) == 1
    assert splits.count("train") > splits.count("val") and splits.count("train") > splits.count("test")
    assert set(splits) == set(T.SPLITS)


def test_stratified_group_split_is_reproducible():
    records = [(f"f{i}.jpg", i % 2) for i in range(60)]
    groups = list(range(60))
    ratios = np.array([0.7, 0.15, 0.15])
    assert T.stratified_group_split(records, groups, ratios, 3) == T.stratified_group_split(records, groups, ratios, 3)


def test_build_split(tiny_dataset):
    split = T.build_split(tiny_dataset, (0.7, 0.15, 0.15), seed=0, group_gap=0)
    assert split["classes"] == ["botrytis_blight", "healthy"] and split["group_gap"] == 0
    assert len(split["items"]) == 60 and {it["split"] for it in split["items"]} == set(T.SPLITS)
    for subset in T.SPLITS:  # every split contains both classes
        assert {it["label"] for it in split["items"] if it["split"] == subset} == {0, 1}
    assert all(len({it["split"] for it in split["items"] if it["group"] == g}) == 1
               for g in {it["group"] for it in split["items"]})


def test_build_split_with_group_gap_records_it(tiny_dataset):
    assert T.build_split(tiny_dataset, (0.7, 0.15, 0.15), 0, group_gap=2)["group_gap"] == 2


def test_build_split_is_reproducible(tiny_dataset):
    ratios = (0.7, 0.15, 0.15)
    assert T.build_split(tiny_dataset, ratios, 5)["items"] == T.build_split(tiny_dataset, ratios, 5)["items"]


def two_day_dataset(root):
    """Two classes with 6 photos each on 1 Nov and 3 each on 10 Nov, every file with different bytes."""
    value = 0
    for folder in ("Healthy", "botrytis blight"):
        for day, count in (("20241101", 6), ("20241110", 3)):
            for i in range(count):
                value += 1
                touch(str(root / folder / f"IMG_{day}_10{i:02d}00.png"), value)
    return str(root)


def test_photo_day():
    assert T.photo_day("Healthy/no_bg_IMG_20241110_205204.png") == "20241110"
    assert T.photo_day("Healthy/leaf.png") is None


def test_build_split_holdout_day_tests_on_that_day_only(tmp_path):
    split = T.build_split(two_day_dataset(tmp_path), (0.7, 0.15, 0.15), seed=0, holdout_day="20241110")
    assert split["holdout_day"] == "20241110"
    for it in split["items"]:
        assert (it["split"] == "test") == ("20241110" in it["path"])
    assert {it["split"] for it in split["items"]} == set(T.SPLITS)  # the other day still gives train and val


def test_build_split_holdout_day_moves_copies_with_their_group(tmp_path):
    root = two_day_dataset(tmp_path)
    # Same bytes as a held-out photo, stored under a 1 Nov name: it must follow that photo into test.
    shutil.copy(tmp_path / "Healthy" / "IMG_20241110_100000.png", tmp_path / "Healthy" / "IMG_20241101_235959.png")
    split = T.build_split(root, (0.7, 0.15, 0.15), seed=0, holdout_day="20241110")
    assert {it["split"] for it in split["items"] if it["path"].endswith("20241101_235959.png")} == {"test"}


def test_build_split_holdout_day_unknown_or_only_day(tmp_path, tiny_dataset):
    with pytest.raises(SystemExit, match="20241101, 20241110"):
        T.build_split(two_day_dataset(tmp_path), (0.7, 0.15, 0.15), 0, holdout_day="20250101")
    with pytest.raises(SystemExit, match="nothing is left"):
        T.build_split(tiny_dataset, (0.7, 0.15, 0.15), 0, holdout_day="20241101")


def test_build_split_exclude_train_keeps_the_split_and_drops_only_train_images(tmp_path):
    root = two_day_dataset(tmp_path)
    base = T.build_split(root, (0.7, 0.15, 0.15), seed=0)
    paths = [it["path"] for it in base["items"]]  # exclude every image: val and test must stay as they were
    split = T.build_split(root, (0.7, 0.15, 0.15), seed=0, exclude_train=set(paths))
    assert [it["split"] for it in split["items"] if it["split"] != "excluded"] == \
           [it["split"] for it in base["items"] if it["split"] != "train"]
    assert {it["split"] for it in split["items"]} <= {"excluded", "val", "test"}
    assert split["num_excluded_from_train"] == sum(it["split"] == "train" for it in base["items"])
    one = next(it["path"] for it in base["items"] if it["split"] == "train")
    part = T.build_split(root, (0.7, 0.15, 0.15), seed=0, exclude_train={one})
    changed = [(a["path"], a["split"], b["split"]) for a, b in zip(base["items"], part["items"]) if a != b]
    assert changed == [(one, "train", "excluded")]


def test_build_split_exclude_train_rejects_unknown_paths(tmp_path):
    with pytest.raises(SystemExit, match="not in"):
        T.build_split(two_day_dataset(tmp_path), (0.7, 0.15, 0.15), 0, exclude_train={"Healthy/nope.png"})


def test_read_path_list_skips_blank_and_comment_lines(tmp_path):
    f = tmp_path / "list.txt"
    f.write_text("# comment\nHealthy/a.png\n\n  botrytis blight/b.png  \n", encoding="utf-8")
    assert T.read_path_list(str(f)) == {"Healthy/a.png", "botrytis blight/b.png"}


def test_build_split_needs_two_classes(tmp_path):
    touch(str(tmp_path / "Only" / "a.jpg"))
    with pytest.raises(SystemExit):
        T.build_split(str(tmp_path), (0.7, 0.15, 0.15), 0)


# ---------------------------------------------------------------- data loading

def test_transforms_output_shape(tiny_dataset):
    img = Image.new("RGB", (48, 48), (10, 120, 30))
    assert T.eval_transform(SIZE)(img).shape == (3, SIZE, SIZE)
    assert T.train_transform(SIZE)(img).shape == (3, SIZE, SIZE)


def test_image_list_dataset_and_loader(tiny_dataset):
    split = T.build_split(tiny_dataset, (0.7, 0.15, 0.15), 0)
    items = [it for it in split["items"] if it["split"] == "val"]
    ds = T.ImageListDataset(split["root"], items, T.eval_transform(SIZE))
    x, y = ds[0]
    assert len(ds) == len(items) and x.shape == (3, SIZE, SIZE) and y in (0, 1)  # RGBA files load as RGB
    batch_x, batch_y = next(iter(T.make_loader(split, "val", SIZE, batch_size=4, workers=0)))
    assert batch_x.shape[1:] == (3, SIZE, SIZE) and len(batch_y) <= 4


# ---------------------------------------------------------------- model

def test_build_model_head():
    model = T.build_model(2, pretrained=False)
    assert model.eval()(torch.randn(1, 3, SIZE, SIZE)).shape == (1, 2)
    assert isinstance(model.classifier[0], nn.Dropout) and model.classifier[1].out_features == 2


def test_set_trainable_stages():
    model = T.build_model(2, pretrained=False)
    T.set_trainable(model, stage=1, unfreeze_from=14)
    assert all(p.requires_grad for p in model.classifier.parameters())
    assert not any(p.requires_grad for p in model.features.parameters())
    T.set_trainable(model, stage=2, unfreeze_from=14)
    assert all(p.requires_grad for p in model.features[14:].parameters())
    assert not any(p.requires_grad for p in model.features[:14].parameters())


def bn_modes(block):
    """Return the set of training flags of the BatchNorm layers in a block."""
    return {m.training for m in block.modules() if isinstance(m, nn.BatchNorm2d)}


def test_freeze_bn_stats():
    model = T.build_model(2, pretrained=False).train()
    T.freeze_bn_stats(model, stage=1, unfreeze_from=14, freeze_all_bn=False)
    assert all(bn_modes(b) <= {False} for b in model.features)  # stage 1: every BatchNorm frozen
    model.train()
    T.freeze_bn_stats(model, stage=2, unfreeze_from=14, freeze_all_bn=False)
    assert bn_modes(model.features[2]) == {False} and bn_modes(model.features[15]) == {True}
    model.train()
    T.freeze_bn_stats(model, stage=2, unfreeze_from=14, freeze_all_bn=True)
    assert bn_modes(model.features[15]) == {False}


def test_load_model_round_trip(trained_run):
    model, ckpt = T.load_model(str(trained_run / "best.pt"))
    assert not model.training
    assert ckpt["classes"] == ["botrytis_blight", "healthy"] and ckpt["img_size"] == SIZE
    assert ckpt["args"]["class_weights"] is True


def test_get_device():
    assert T.get_device("cpu").type == "cpu"
    assert isinstance(T.get_device("auto"), torch.device)


# ---------------------------------------------------------------- metrics

def test_classification_metrics_known_case():
    m = T.classification_metrics([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], ["a", "b"])
    assert m["confusion_matrix"] == [[1, 1], [1, 2]]
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["per_class"]["a"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["b"]["precision"] == pytest.approx(2 / 3)
    assert m["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)


def test_classification_metrics_class_never_present():
    m = T.classification_metrics([0, 0, 0], [0, 0, 1], ["a", "b"])
    assert m["per_class"]["b"]["recall"] == 0.0 and m["per_class"]["b"]["support"] == 0
    assert not np.isnan(m["macro_f1"])


def test_tune_bias_moves_threshold_when_it_helps():
    # class 0 (blight) is under-scored: its examples score 1.0 vs 1.5, so plain argmax calls them class 1
    scores = np.array([[1.0, 1.5]] * 5 + [[0.0, 2.0]] * 5)
    y_true = np.array([0] * 5 + [1] * 5)
    bias = T.tune_bias(y_true, scores, ["blight", "healthy"])
    assert bias[0] > 0 and bias[1] == 0.0  # the smallest shift that fixes it is 0.5 (a tie, which argmax gives to class 0)
    assert T.classification_metrics(y_true, (scores + bias).argmax(1), ["blight", "healthy"])["macro_f1"] == 1.0


def test_tune_bias_stays_zero_when_already_perfect():
    scores = np.array([[2.0, 0.0]] * 5 + [[0.0, 2.0]] * 5)
    assert list(T.tune_bias(np.array([0] * 5 + [1] * 5), scores, ["a", "b"])) == [0.0, 0.0]


def test_predict_scores_and_evaluate(trained_run):
    model, ckpt = T.load_model(str(trained_run / "best.pt"))
    split = json.loads((trained_run / "split.json").read_text(encoding="utf-8"))
    loader = T.make_loader(split, "test", SIZE, batch_size=4, workers=0)
    y_true, scores = T.predict_scores(model, loader, torch.device("cpu"))
    assert scores.shape == (len(y_true), 2)
    metrics = T.evaluate(model, loader, torch.device("cpu"), ckpt["classes"])
    assert sum(v["support"] for v in metrics["per_class"].values()) == len(y_true)


def test_peak_memory_mb_on_cpu():
    peak, gpu = T.peak_memory_mb(torch.device("cpu"))
    assert peak > 0 and gpu is None


# ---------------------------------------------------------------- helpers

def test_set_seed_makes_random_numbers_repeat():
    T.set_seed(7)
    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    T.set_seed(7)
    assert first == (random.random(), float(np.random.rand()), float(torch.rand(1)))


def test_write_json_round_trip(tmp_path):
    T.write_json(str(tmp_path / "x.json"), {"a": [1, 2], "b": "c"})
    assert json.loads((tmp_path / "x.json").read_text(encoding="utf-8")) == {"a": [1, 2], "b": "c"}


# ---------------------------------------------------------------- a whole (tiny) run

def test_main_writes_every_output(trained_run):
    for name in ("best.pt", "split.json", "history.json", "test.json"):
        assert (trained_run / name).exists()
    history = json.loads((trained_run / "history.json").read_text(encoding="utf-8"))
    assert {"train_seconds", "total_seconds", "peak_memory_mb", "device"} <= set(history)
    assert len(history["history"]) == 2 and history["args"]["tune_bias"] is True
    test = json.loads((trained_run / "test.json").read_text(encoding="utf-8"))
    assert "bias_shift" in test and "before_bias_tuning" in test


def test_main_refuses_to_overwrite(trained_run, tiny_dataset, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["training", "--data", tiny_dataset, "--out", str(trained_run)])
    with pytest.raises(SystemExit):
        T.main()


def test_main_missing_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["training", "--data", str(tmp_path / "nope")])
    with pytest.raises(SystemExit):
        T.main()
