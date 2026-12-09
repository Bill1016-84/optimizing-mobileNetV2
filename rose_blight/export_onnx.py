"""Export a trained model to ONNX and check that it predicts the same as PyTorch.

Reads best.pt and split.json from a model folder written by training.py, writes model.onnx next to them, then
runs the same images through both versions and prints how often the predictions agree.

Example:
    python -m rose_blight.export_onnx --model model/rose_binary_224_224_s0
"""
import argparse
import json
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from .training import ImageListDataset, eval_transform, load_model


def export(model, size, path):
    """Save the model as ONNX with a fixed input of one 3 x size x size image.

    Args:
        model: trained model in eval mode.
        size: input side length in pixels.
        path: output .onnx file path.
    """
    torch.onnx.export(model, torch.randn(1, 3, size, size), path, input_names=["image"],
                      output_names=["scores"], dynamo=False)
    onnx.checker.check_model(onnx.load(path))  # raises if the file is not a valid ONNX model


def compare(model, session, items, root, size):
    """Run the same images through PyTorch and ONNX Runtime and compare the results.

    Args:
        model: trained PyTorch model in eval mode.
        session: onnxruntime InferenceSession of the exported model.
        items: list of split.json items (dicts with "path" and "label").
        root: dataset folder the item paths are relative to.
        size: input side length in pixels.

    Returns:
        (fraction of images with the same predicted class, largest difference in any raw score).
    """
    loader = DataLoader(ImageListDataset(root, items, eval_transform(size)), batch_size=1)
    same, max_diff = 0, 0.0
    with torch.no_grad():
        for x, _ in loader:
            torch_scores = model(x).numpy()
            onnx_scores = session.run(None, {"image": x.numpy()})[0]
            same += int(torch_scores.argmax() == onnx_scores.argmax())
            max_diff = max(max_diff, float(np.abs(torch_scores - onnx_scores).max()))
    return same / len(items), max_diff


def main():
    """Export the model folder's best.pt to ONNX and print the agreement check."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model folder written by training.py.")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"], help="Images to compare on.")
    args = ap.parse_args()

    model, ckpt = load_model(os.path.join(args.model, "best.pt"))
    size = ckpt["img_size"]
    path = os.path.join(args.model, "model.onnx")
    export(model, size, path)
    with open(os.path.join(args.model, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    items = [it for it in split["items"] if it["split"] == args.split]

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    agreement, max_diff = compare(model, session, items, split["root"], size)
    print(f"Saved {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    print(f"{args.split}: predictions agree on {agreement:.1%} of {len(items)} images; "
          f"largest score difference {max_diff:.2e}")


if __name__ == "__main__":
    main()
