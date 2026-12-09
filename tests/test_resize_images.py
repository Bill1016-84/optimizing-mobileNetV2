"""Tests for rose_blight.resize_images: finding images, the leaf box, alpha flattening and the resized copies."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

from rose_blight import resize_images as R

from .helpers import build_tiny_dataset


def rgba_with_rect(box, side=100, alpha=255):
    """Return a transparent RGBA image with one opaque green rectangle at box = (left, top, right, bottom)."""
    arr = np.zeros((side, side, 4), dtype=np.uint8)
    left, top, right, bottom = box
    arr[top:bottom, left:right] = (0, 200, 0, alpha)
    return Image.fromarray(arr, "RGBA")


def test_find_images_sorted_and_filtered(tmp_path):
    for name in ("b/z.png", "a/y.JPG", "a/x.jpg", "a/notes.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        (Image.new("RGB", (2, 2)).save(path, format="PNG") if not name.endswith(".txt") else path.write_text("x"))
    found = [os.path.relpath(p, tmp_path).replace(os.sep, "/") for p in R.find_images(str(tmp_path))]
    assert found == ["a/x.jpg", "a/y.JPG", "b/z.png"]


def test_leaf_box_is_a_square_around_the_leaf():
    img = rgba_with_rect((30, 40, 70, 60))  # 40 wide, 20 tall
    assert R.leaf_box(img, margin=0) == (30, 30, 70, 70)  # square on the longer side, centred on the leaf
    left, top, right, bottom = R.leaf_box(img)  # default 5% margin on each side
    assert right - left == bottom - top == 44


def test_leaf_box_ignores_faint_pixels_and_empty_images():
    assert R.leaf_box(rgba_with_rect((10, 10, 20, 20), alpha=10)) is None  # below min_alpha
    assert R.leaf_box(Image.new("RGBA", (50, 50), (0, 0, 0, 0))) is None


def test_leaf_box_may_reach_outside_the_image():
    left, top, _, _ = R.leaf_box(rgba_with_rect((0, 0, 10, 10)))
    assert left < 0 and top < 0


def test_resize_dataset_writes_rgb_copies(tmp_path):
    root = build_tiny_dataset(tmp_path / "rose", n_healthy=3, n_blight=2)
    stats = R.resize_dataset(root, [32, 16])
    assert stats["n"] == 5 and stats["modes"] == {"RGBA": 5} and stats["in_bytes"] > 0
    for size in (32, 16):
        files = R.find_images(f"{root}_{size}")
        assert len(files) == 5 and stats["out_bytes"][size] > 0
        with Image.open(files[0]) as img:
            assert img.mode == "RGB" and img.size == (size, size) and img.format == "PNG"
    assert os.path.isdir(f"{root}_32/Healthy") and os.path.isdir(f"{root}_32/botrytis blight")  # class folders kept


def test_resize_dataset_flattens_onto_black_using_alpha(tmp_path):
    arr = np.zeros((8, 8, 4), dtype=np.uint8)
    arr[:, :4] = (255, 255, 255, 128)  # half-transparent white on the left
    arr[:, 4:] = (255, 0, 0, 0)  # fully transparent red on the right: stored colour must not show
    path = tmp_path / "rose" / "A" / "x.jpg"
    path.parent.mkdir(parents=True)
    Image.fromarray(arr, "RGBA").save(path, format="PNG")
    R.resize_dataset(str(tmp_path / "rose"), [8])
    out = np.asarray(Image.open(tmp_path / "rose_8" / "A" / "x.png"))
    assert abs(int(out[0, 0, 0]) - 128) <= 1 and tuple(out[0, 7]) == (0, 0, 0)


def test_resize_dataset_accepts_rgb_input(tmp_path):
    path = tmp_path / "rose" / "A" / "x.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (6, 6), (10, 20, 30)).save(path)
    R.resize_dataset(str(tmp_path / "rose"), [4])
    assert tuple(Image.open(tmp_path / "rose_4" / "A" / "x.png").getpixel((1, 1))) == (10, 20, 30)


def test_resize_dataset_crop_leaf_goes_to_its_own_folder(tmp_path):
    path = tmp_path / "rose" / "A" / "x.jpg"
    path.parent.mkdir(parents=True)
    rgba_with_rect((40, 40, 60, 60)).save(path, format="PNG")  # small leaf in the middle
    R.resize_dataset(str(tmp_path / "rose"), [10], crop_leaf=True)
    assert not (tmp_path / "rose_10").exists()
    out = np.asarray(Image.open(tmp_path / "rose_leaf_10" / "A" / "x.png"))
    assert (out[..., 1] > 100).mean() > 0.6  # the 20x20 leaf filled 4% of the 100x100 image; now it fills the frame


def test_resize_dataset_rejects_names_that_collide(tmp_path):
    for name in ("x.jpg", "x.png"):
        path = tmp_path / "rose" / "A" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (4, 4)).save(path, format="PNG")
    with pytest.raises(SystemExit):
        R.resize_dataset(str(tmp_path / "rose"), [4])


def test_main_and_summary(tmp_path, monkeypatch, capsys):
    root = build_tiny_dataset(tmp_path / "rose", n_healthy=2, n_blight=2)
    monkeypatch.setattr(sys, "argv", ["resize_images", "--data", root, "--sizes", "16"])
    R.main()
    out = capsys.readouterr().out
    assert "Images: 4" in out and "Output 16x16" in out and "RGBA" in out


def test_main_missing_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["resize_images", "--data", str(tmp_path / "nope")])
    with pytest.raises(SystemExit):
        R.main()
