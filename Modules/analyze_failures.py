"""List which images a trained model gets wrong, with confidence, brightness and sharpness.

Brightness and sharpness are given twice: over the whole image, and over the leaf pixels only (leaf_*
columns), because on a black background the whole-image values mostly follow the size of the leaf.

Loads best.pt and split.json from a model folder written by training.py, predicts every image of one split
(default: test) and writes <split>_predictions.csv into that folder. Prints the mistakes, most confident first.

Example:
    python -m Modules.analyze_failures --model model/rose_binary_224_224_s0
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .training import ImageListDataset, eval_transform, get_device, load_model


def predict(model, items, root, size, device):
    """Predict the class of every item.

    Args:
        model: trained model in eval mode, already on device.
        items: list of split.json items (dicts with "path" and "label").
        root: dataset folder the item paths are relative to.
        size: input side length the model was trained with.
        device: torch device.

    Returns:
        (predicted class indices, confidences), both lists in the order of items.
    """
    loader = DataLoader(ImageListDataset(root, items, eval_transform(size)), batch_size=32)
    preds, confs = [], []
    with torch.no_grad():
        for x, _ in loader:
            conf, pred = torch.softmax(model(x.to(device)), dim=1).max(dim=1)  # confidence = top probability
            preds += pred.cpu().tolist()
            confs += conf.cpu().tolist()
    return preds, confs


def image_stats(path, size):
    """Measure brightness and sharpness of an image at the model's input size.

    Args:
        path: image file path.
        size: side length to resize to before measuring (keeps images comparable).

    Returns:
        (brightness, sharpness): mean gray level 0-255; variance of a Laplacian filter (low = blurry).
    """
    with Image.open(path) as img:
        gray = np.asarray(img.convert("L").resize((size, size)), dtype=np.float64)
    # Laplacian = sum of the 4 neighbours minus 4x the pixel; sharp edges give a high variance.
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    return gray.mean(), lap.var()


def leaf_stats(path, size, threshold=12, border=2):
    """Measure brightness and sharpness on the leaf pixels only, ignoring the black background.

    The whole-image measures of image_stats mostly follow how much of the frame the leaf fills: a small leaf
    gives a dark image with few edges whatever the lighting or focus. Here the leaf is every pixel whose
    brightest colour channel is above a threshold, and sharpness skips a band along the leaf outline, where
    the step from leaf to black background would otherwise dominate.

    Args:
        path: image file path (leaf on a black background).
        size: side length to resize to before measuring.
        threshold: a pixel is leaf if its largest RGB value (0-255) is above this.
        border: width in pixels of the outline band left out of the sharpness.

    Returns:
        (leaf_fraction, leaf_brightness, leaf_sharpness): share of the frame that is leaf (0-1); mean gray
        level of the leaf pixels; variance of the Laplacian inside the leaf. The last two are nan when there
        are no such pixels.
    """
    with Image.open(path) as img:
        rgb = img.convert("RGB").resize((size, size))
        gray = np.asarray(rgb.convert("L"), dtype=np.float64)
        mask = np.asarray(rgb).max(axis=2) > threshold
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1]
    inner = mask
    for _ in range(border + 1):  # +1: the Laplacian itself reaches one pixel to each side
        padded = np.pad(inner, 1)  # outside the frame counts as background
        inner = (padded[1:-1, 1:-1] & padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:])
    inner = inner[1:-1, 1:-1]
    brightness = gray[mask].mean() if mask.any() else float("nan")
    sharpness = lap[inner].var() if inner.any() else float("nan")
    return float(mask.mean()), float(brightness), float(sharpness)


def mean_of(rows, name):
    """Mean of one column over a list of row dicts.

    Args:
        rows: list of dicts.
        name: key to average.

    Returns:
        The mean, or nan if rows is empty.
    """
    return float(np.nanmean([r[name] for r in rows])) if rows else float("nan")


def main():
    """Predict one split, save the per-image CSV and print the mistakes."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model folder written by training.py.")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--top", type=int, default=20, help="How many mistakes to print.")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu.")
    args = ap.parse_args()

    device = get_device(args.device)
    model, ckpt = load_model(os.path.join(args.model, "best.pt"), map_location=device)
    model.to(device)
    classes, size = ckpt["classes"], ckpt["img_size"]
    with open(os.path.join(args.model, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    items = [it for it in split["items"] if it["split"] == args.split]
    preds, confs = predict(model, items, split["root"], size, device)

    rows = []
    for it, pred, conf in zip(items, preds, confs):
        path = os.path.join(split["root"], it["path"])
        brightness, sharpness = image_stats(path, size)
        leaf_fraction, leaf_brightness, leaf_sharpness = leaf_stats(path, size)
        rows.append({"path": it["path"], "true": classes[it["label"]], "pred": classes[pred],
                     "correct": it["label"] == pred, "confidence": round(conf, 4),
                     "brightness": round(brightness, 1), "sharpness": round(sharpness, 1),
                     "leaf_fraction": round(leaf_fraction, 3), "leaf_brightness": round(leaf_brightness, 1),
                     "leaf_sharpness": round(leaf_sharpness, 1)})

    out = os.path.join(args.model, f"{args.split}_predictions.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    wrong = sorted((r for r in rows if not r["correct"]), key=lambda r: -r["confidence"])
    print(f"{args.split}: {len(rows) - len(wrong)}/{len(rows)} correct, {len(wrong)} wrong. Saved {out}")
    for r in wrong[:args.top]:
        print(f"  {r['true']} -> {r['pred']}  conf {r['confidence']:.2f}  bright {r['brightness']:.0f}  "
              f"sharp {r['sharpness']:.0f}  {r['path']}")
    right = [r for r in rows if r["correct"]]
    for name in ("brightness", "sharpness", "leaf_fraction", "leaf_brightness", "leaf_sharpness"):
        print(f"Mean {name}: correct {mean_of(right, name):.3g}, wrong {mean_of(wrong, name):.3g}")


if __name__ == "__main__":
    main()
