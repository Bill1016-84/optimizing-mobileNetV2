"""Quick post-training INT8 preview: quantize an exported ONNX model and measure what it costs.

This is an interim step; quantization-aware training (QAT) is the goal for the final. Reads model.onnx and
split.json from a model folder (run export_onnx.py first), calibrates on random training images, writes
model_int8.onnx and test_int8.json next to them, and compares the original and INT8 models on the test split.

Example:
    python -m rose_blight.quantize_int8 --model model/rose_binary_224_224_s0
"""
import argparse
import gc
import json
import os
import random
import time

import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from .training import ImageListDataset, classification_metrics, eval_transform

# minmax uses the full range seen; percentile cuts off rare extreme values for finer steps.
METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile}

ort.set_default_logger_severity(3)  # errors only; quantizing prints dozens of harmless warnings


class ImageReader(CalibrationDataReader):
    """Feeds calibration images to the quantizer one at a time."""

    def __init__(self, root, items, size):
        """Prepare the images.

        Args:
            root: dataset folder the item paths are relative to.
            items: list of split.json items to calibrate on.
            size: input side length in pixels.
        """
        loader = DataLoader(ImageListDataset(root, items, eval_transform(size)), batch_size=1)
        self.inputs = iter({"image": x.numpy()} for x, _ in loader)

    def get_next(self):
        """Return the next input dict, or None when the images run out."""
        return next(self.inputs, None)


def evaluate(path, items, root, size, classes):
    """Score an ONNX model on a list of images.

    Args:
        path: .onnx file path.
        items: list of split.json items (dicts with "path" and "label").
        root: dataset folder the item paths are relative to.
        size: input side length in pixels.
        classes: class names in label order.

    Returns:
        (metrics dict as in test.json, list of predicted class indices).
    """
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    preds, labels = [], []
    for x, y in DataLoader(ImageListDataset(root, items, eval_transform(size)), batch_size=1):
        preds.append(int(session.run(None, {"image": x.numpy()})[0].argmax()))
        labels.append(int(y))
    return classification_metrics(labels, preds, classes), preds


def describe(name, path, metrics):
    """Print one line with file size, accuracy, Macro-F1 and recall per class.

    Args:
        name: label for the line.
        path: model file (for its size).
        metrics: metrics dict from evaluate.
    """
    recalls = "  ".join(f"{c} {v['recall']:.3f}" for c, v in metrics["per_class"].items())
    print(f"{name:5s} {os.path.getsize(path) / 1e6:6.2f} MB  acc {metrics['accuracy']:.4f}  "
          f"macro-F1 {metrics['macro_f1']:.4f}  recall: {recalls}")


def quantize(fp32, int8, split, size, n_calib=100, seed=0, method="minmax"):
    """Convert an fp32 ONNX model to INT8 with post-training static quantization.

    Args:
        fp32: input .onnx file path.
        int8: output .onnx file path.
        split: split.json contents (root, classes, items).
        size: input side length in pixels.
        n_calib: number of training images to calibrate on.
        seed: seed for choosing the calibration images.
        method: key of METHODS.

    Returns:
        The list of calibration items used.
    """
    # Calibrate on training images only (never val or test), chosen at random so both classes appear.
    train = [it for it in split["items"] if it["split"] == "train"]
    calib = random.Random(seed).sample(train, min(n_calib, len(train)))
    pre = int8 + ".pre.onnx"
    quant_pre_process(fp32, pre)  # ONNX Runtime's recommended cleanup: folds constants so biases are initializers
    quantize_static(pre, int8, ImageReader(split["root"], calib, size), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                    calibrate_method=METHODS[method])
    # On Windows ONNX Runtime can still hold the temporary file for a moment after quantizing (seen once in
    # five runs), so release leftover sessions first and retry a few times.
    gc.collect()
    for attempt in range(5):
        try:
            os.remove(pre)  # temporary file
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(1)
    return calib


def main():
    """Quantize the model folder's model.onnx to INT8 and compare it with the original."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model folder with model.onnx and split.json.")
    ap.add_argument("--calib", type=int, default=100, help="Number of training images to calibrate on.")
    ap.add_argument("--seed", type=int, default=0, help="Seed for choosing the calibration images.")
    ap.add_argument("--method", default="minmax", choices=sorted(METHODS),
                    help="How the value range of each layer is chosen from the calibration images.")
    args = ap.parse_args()

    fp32 = os.path.join(args.model, "model.onnx")
    int8 = os.path.join(args.model, "model_int8.onnx")
    if not os.path.exists(fp32):
        raise SystemExit(f"{fp32} not found; run python -m rose_blight.export_onnx first.")
    with open(os.path.join(args.model, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    root, classes = split["root"], split["classes"]
    size = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"]).get_inputs()[0].shape[2]

    calib = quantize(fp32, int8, split, size, args.calib, args.seed, args.method)

    test = [it for it in split["items"] if it["split"] == "test"]
    fp32_metrics, fp32_preds = evaluate(fp32, test, root, size, classes)
    int8_metrics, int8_preds = evaluate(int8, test, root, size, classes)
    with open(os.path.join(args.model, "test_int8.json"), "w", encoding="utf-8") as f:
        json.dump(int8_metrics, f, indent=1)

    describe("fp32", fp32, fp32_metrics)
    describe("int8", int8, int8_metrics)
    agree = sum(a == b for a, b in zip(fp32_preds, int8_preds)) / len(test)
    print(f"Predictions agree on {agree:.1%} of {len(test)} test images "
          f"(calibrated on {len(calib)} train images, {args.method})")


if __name__ == "__main__":
    main()
