"""Quantization-aware training (QAT): fine-tune a trained model with simulated INT8 rounding, then quantize it.

Post-training quantization (quantize_int8.py) rounds weights the model never saw rounded. QAT inserts
fake-quantize steps (round to 8 bits, convert back to float) after every layer and trains a few more epochs,
so the weights move to values that survive the rounding. The result is exported as a normal fp32 ONNX model
and converted to INT8 with the same static quantization as quantize_int8.py, so the two INT8 files differ
only in the weights they start from.

Reads best.pt and split.json from a model folder written by training.py and writes next to them:
    model_qat.onnx        fp32 model with the QAT weights (BatchNorm folded)
    model_qat_int8.onnx   INT8 model
    test_qat_int8.json    test metrics of the INT8 model
    qat.json              per-epoch history, time and peak memory
With --no-fake-quant (a control run: same epochs, no rounding simulation) the files are named model_ctrl*.onnx,
test_ctrl_int8.json and ctrl.json instead.

Example:
    python -m rose_blight.qat --model model/rose_binary_224_224_s0
"""
import argparse
import copy
import json
import os
import time
import warnings
from collections import Counter

# PyTorch has no fake-quantize operator for Apple MPS; this lets that one operator run on the CPU while the
# rest stays on the GPU (about 13x faster than all-CPU). Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import onnx  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.ao.nn.intrinsic.qat import ConvBn2d, ConvBnReLU2d, freeze_bn_stats  # noqa: E402
from torch.ao.quantization import (FakeQuantize, MovingAverageMinMaxObserver,  # noqa: E402
                                   MovingAveragePerChannelMinMaxObserver, QConfig, QConfigMapping,
                                   disable_fake_quant, disable_observer, enable_observer)
from torch.ao.quantization.quantize_fx import prepare_qat_fx  # noqa: E402
from torch.nn.utils.fusion import fuse_conv_bn_weights  # noqa: E402

from . import quantize_int8  # noqa: E402
from .training import (_LOADERS, evaluate, get_device, load_model, make_loader, peak_memory_mb,  # noqa: E402
                      predict_scores, set_seed, tune_bias, write_json)

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="torch.ao")


def qat_config():
    """Fake-quantize settings that mirror quantize_int8.py.

    Returns:
        QConfigMapping with unsigned 8-bit activations (one range per layer) and signed 8-bit weights
        (one symmetric range per output channel).
    """
    activation = FakeQuantize.with_args(observer=MovingAverageMinMaxObserver, quant_min=0, quant_max=255,
                                        dtype=torch.quint8, qscheme=torch.per_tensor_affine)
    weight = FakeQuantize.with_args(observer=MovingAveragePerChannelMinMaxObserver, quant_min=-128,
                                    quant_max=127, dtype=torch.qint8, qscheme=torch.per_channel_symmetric,
                                    ch_axis=0)
    return QConfigMapping().set_global(QConfig(activation=activation, weight=weight))


def train_epoch(model, loader, optimizer, criterion, device):
    """Train one epoch with fake quantization on and BatchNorm statistics frozen.

    Args:
        model: model prepared by prepare_qat_fx.
        loader: training DataLoader.
        optimizer: optimizer over the model parameters.
        criterion: loss function.
        device: torch device.

    Returns:
        Mean training loss.
    """
    model.train()
    model.apply(enable_observer)
    model.apply(freeze_bn_stats)  # same choice as training.py: keep the pretrained statistics
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    model.apply(disable_observer)  # value ranges must not be updated by validation images
    return total / max(n, 1)


def export_fp32(model, size, path):
    """Save the QAT weights as a plain fp32 ONNX model (fake quantization switched off, BatchNorm folded).

    Args:
        model: model prepared by prepare_qat_fx.
        size: input side length in pixels.
        path: output .onnx file path.
    """
    plain = copy.deepcopy(model).cpu().eval()
    plain.apply(disable_fake_quant)
    plain.apply(disable_observer)
    # A QAT conv+BatchNorm pair does not export as a foldable pair, so merge each one into a single conv here.
    for name, module in list(plain.named_modules()):
        if isinstance(module, ConvBn2d):
            bn = module.bn
            weight, bias = fuse_conv_bn_weights(module.weight, module.bias, bn.running_mean, bn.running_var,
                                                bn.eps, bn.weight, bn.bias)
            conv = nn.Conv2d(module.in_channels, module.out_channels, module.kernel_size, module.stride,
                             module.padding, module.dilation, module.groups)
            conv.weight, conv.bias = weight, bias
            fused = nn.Sequential(conv, nn.ReLU()) if isinstance(module, ConvBnReLU2d) else conv
            parent, _, child = name.rpartition(".")
            setattr(plain.get_submodule(parent), child, fused)
    torch.onnx.export(plain, torch.randn(1, 3, size, size), path, input_names=["image"],
                      output_names=["scores"], dynamo=False)
    onnx.checker.check_model(onnx.load(path))


def main():
    """Run QAT on the model folder's best.pt and compare the INT8 result with post-training quantization."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Model folder written by training.py.")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-5, help="Learning rate for all layers.")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", type=int, default=100, help="Number of training images to calibrate on.")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu.")
    ap.add_argument("--no-fake-quant", action="store_true",
                    help="Control run: the same epochs and settings with the rounding simulation switched off, "
                         "to separate the effect of QAT from the extra training. Writes model_ctrl* files.")
    args = ap.parse_args()
    tag = "ctrl" if args.no_fake_quant else "qat"  # prefix of the output files

    t_start = time.time()
    set_seed(args.seed)
    device = get_device(args.device)
    model, ckpt = load_model(os.path.join(args.model, "best.pt"))
    size, classes, train_args = ckpt["img_size"], ckpt["classes"], ckpt["args"]
    with open(os.path.join(args.model, "split.json"), encoding="utf-8") as f:
        split = json.load(f)
    loaders = {s: make_loader(split, s, size, args.batch_size, args.workers) for s in ("train", "val")}
    _LOADERS.append(loaders)

    weights = None
    if train_args.get("class_weights"):  # keep the loss the model was trained with
        counts = Counter(it["label"] for it in split["items"] if it["split"] == "train")
        weights = torch.tensor([sum(counts.values()) / (len(classes) * counts[i]) for i in range(len(classes))],
                               dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=train_args.get("label_smoothing", 0.0))

    model = prepare_qat_fx(model.train(), qat_config(), (torch.randn(1, 3, size, size),)).to(device)
    if args.no_fake_quant:
        model.apply(disable_fake_quant)  # train_epoch only switches observers, so this stays off
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=train_args.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    print(f"Device: {device}  QAT {args.epochs} epochs  lr {args.lr}")
    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_epoch(model, loaders["train"], optimizer, criterion, device)
        scheduler.step()
        val = evaluate(model, loaders["val"], device, classes)  # with fake quantization on
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": val["macro_f1"],
                        "val_accuracy": val["accuracy"], "seconds": time.time() - t0})
        print(f"[qat] epoch {epoch:2d}/{args.epochs}  loss {loss:.4f}  "
              f"val macro-F1 {val['macro_f1']:.4f}  acc {val['accuracy']:.4f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_state = val["macro_f1"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    bias_shift = None
    if train_args.get("tune_bias"):  # the weights moved, so redo the score shift training.py tuned on val
        y_true, scores = predict_scores(model, loaders["val"], device)
        bias_shift = [float(b) for b in tune_bias(y_true, scores, classes)]
        head = [m for m in model.modules() if isinstance(m, nn.Linear)][-1]
        head.bias.data += torch.tensor(bias_shift, dtype=head.bias.dtype, device=device)
        print("Score shift per class: " + "  ".join(f"{c} {b:+.2f}" for c, b in zip(classes, bias_shift)))
    train_seconds = time.time() - t_start

    fp32 = os.path.join(args.model, f"model_{tag}.onnx")
    int8 = os.path.join(args.model, f"model_{tag}_int8.onnx")
    export_fp32(model, size, fp32)
    calib = quantize_int8.quantize(fp32, int8, split, size, args.calib, args.seed)

    test = [it for it in split["items"] if it["split"] == "test"]
    metrics, _ = quantize_int8.evaluate(int8, test, split["root"], size, classes)
    write_json(os.path.join(args.model, f"test_{tag}_int8.json"), metrics)
    peak, gpu = peak_memory_mb(device)
    write_json(os.path.join(args.model, f"{tag}.json"),
               {"args": vars(args), "device": str(device), "history": history, "best_val_macro_f1": best_f1,
                "bias_shift": bias_shift,
                "train_seconds": train_seconds, "total_seconds": time.time() - t_start,
                "peak_memory_mb": peak, "gpu_memory_mb": gpu})

    ptq = os.path.join(args.model, "model_int8.onnx")
    if os.path.exists(ptq):  # written by quantize_int8.py; shown for comparison when present
        quantize_int8.describe("ptq", ptq, quantize_int8.evaluate(ptq, test, split["root"], size, classes)[0])
    quantize_int8.describe(tag, int8, metrics)
    print(f"{'Control (no fake quantization)' if args.no_fake_quant else 'QAT'} took {train_seconds:.0f} s (calibrated on {len(calib)} train images)")


if __name__ == "__main__":
    main()
