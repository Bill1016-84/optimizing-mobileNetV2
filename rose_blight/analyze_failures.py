"""List which images a trained model gets wrong, with confidence, brightness and sharpness.

Loads best.pt and split.json from a model folder written by training.py, predicts every image of one split
(default: test) and writes <split>_predictions.csv into that folder. Prints the mistakes, most confident first.

Example:
    python -m rose_blight.analyze_failures --model model/rose_binary_224_224_s0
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


def mean_of(rows, name):
    """Mean of one column over a list of row dicts.

    Args:
        rows: list of dicts.
        name: key to average.

    Returns:
        The mean, or nan if rows is empty.
    """
    return float(np.mean([r[name] for r in rows])) if rows else float("nan")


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
        brightness, sharpness = image_stats(os.path.join(split["root"], it["path"]), size)
        rows.append({"path": it["path"], "true": classes[it["label"]], "pred": classes[pred],
                     "correct": it["label"] == pred, "confidence": round(conf, 4),
                     "brightness": round(brightness, 1), "sharpness": round(sharpness, 1)})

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
    for name in ("brightness", "sharpness"):
        print(f"Mean {name}: correct {mean_of(right, name):.1f}, wrong {mean_of(wrong, name):.1f}")


if __name__ == "__main__":
    main()
