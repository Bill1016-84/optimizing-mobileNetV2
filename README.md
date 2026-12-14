# rose-classification-optimization
Optimizing MobileNetV2 to work on low-end mobile devices classifying rose blight using an optimized dataset

## Purpose

This repository is a Python package for one task: telling healthy rose leaves from leaves with Botrytis blight on
small devices (low-end phones, drones). It trains a MobileNetV2 classifier, then shrinks and speeds it up, and
measures what each step costs:

- **Train:** transfer learning from ImageNet with a leak-safe train/validation/test split.
- **Shrink the input:** pre-resize the images once (224 or 160 pixels), optionally cropped to the leaf.
- **Shrink the model:** export to ONNX, then INT8 quantization, either after training or with
  quantization-aware training (QAT).
- **Measure:** accuracy, Macro-F1 and per-class recall; spread over several runs; file size, parameters, memory
  and CPU latency; per-image failure analysis.

## Layout

| Path | Purpose |
|---|---|
| `README.md` | This file: purpose, layout and usage |
| `__init__.py` | Marks the repository as a Python package |
| `Modules/` | All the code, one module per step |
| `Modules/__init__.py` | Marks the folder as a package; lists the modules |
| `Modules/resize_images.py` | Pre-resize the dataset once (RGBA flattened onto black, optional leaf crop) |
| `Modules/training.py` | Grouped split, two-stage fine-tuning, one test evaluation |
| `Modules/analyze_failures.py` | Per-image predictions with confidence, brightness and sharpness |
| `Modules/quality_grid.py` | Picture grids of the lowest and highest quality scores, to check them by eye |
| `Modules/export_onnx.py` | PyTorch model to ONNX, with a prediction-agreement check |
| `Modules/quantize_int8.py` | Post-training INT8 quantization of the ONNX model |
| `Modules/qat.py` | Quantization-aware training, then INT8 |
| `Modules/benchmark.py` | File size, parameters, memory and CPU latency |
| `Modules/summarize_runs.py` | Mean, standard deviation and range of test metrics over several runs |
| `Modules/simulate_limits.py` | Time an ONNX model under simulated phone limits: one pinned core, a CPU cap, a memory cap (Windows only; needs the `rust/` build) |
| `rust/` | `rose-infer`: runs the exported ONNX models from Rust (predict, evaluate, benchmark) |
| `Test/` | Unit tests, one `test_*.py` per module (`pytest`), run on tiny synthetic data |
| `OPTIMIZATION_LOG.md` | What each optimization step changed, measured over 5 splits |
| `data/` | Datasets, one subfolder per class (not in git) |
| `model/` | Trained models and benchmark results (not in git) |

The Python code runs on macOS and Windows; there are no shell scripts. The optional Rust runtime needs a Rust
toolchain and was built on macOS only. Every module has a command line:
run it from the repository root with `python -m Modules.<module> --help`.

## Installation

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For an NVIDIA GPU on Windows, install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/).

## Quick start

A typical run, from raw images to a measured INT8 model (paths follow the default output names):

```bash
# 1. Resize the images once, to 224 and 160 pixels  ->  data/rose_binary_224, data/rose_binary_160
python -m Modules.resize_images --data data/rose_binary --sizes 224 160

# 2. Train and test (three seeds give a spread)  ->  model/rose_binary_224_224_s0 ...
python -m Modules.training --data data/rose_binary_224 --img-size 224 --group-gap 2 --seed 0
python -m Modules.summarize_runs "model/rose_binary_224_224_s*"

# 3. Export to ONNX, then INT8 (after training, or with QAT)
python -m Modules.export_onnx --model model/rose_binary_224_224_s0
python -m Modules.quantize_int8 --model model/rose_binary_224_224_s0
python -m Modules.qat --model model/rose_binary_224_224_s0

# 4. Measure size, memory and CPU latency (appends a row to model/benchmarks.csv)
python -m Modules.benchmark --model model/rose_binary_224_224_s0/model_int8.onnx

# 5. See which test images are wrong, and how confident the model was
python -m Modules.analyze_failures --model model/rose_binary_224_224_s0
```

The functions can also be used from Python:

```python
from Modules.training import build_split, load_model

split = build_split("data/rose_binary_224", ratios=(0.7, 0.15, 0.15), seed=0, group_gap=2)
model, checkpoint = load_model("model/rose_binary_224_224_s0/best.pt")
print(checkpoint["classes"], checkpoint["img_size"])
```

## Tests

```bash
python -m pytest
```

`pytest` is listed in `requirements.txt`.

The tests build a tiny synthetic dataset and a tiny random-weight model, so they need no real data and no
downloads. They cover the split and grouping, metrics, score-shift tuning, a short full training run, resizing,
ONNX export, INT8 conversion, QAT, benchmarking and the run summary, and take under a minute.

## Dataset

Mendeley dataset `p3g46cwz7r` (https://data.mendeley.com/datasets/p3g46cwz7r/1). Download the zip and
copy the `Perfect Data Set/rose` folder to `data/rose`:

```
data/rose/
├── botrytis blight/
├── Healthy/
├── Pest Damage/
└── Rose Mosaic Virus/
```

Each subfolder is one class. Class names are the folder names in lowercase snake_case
(`botrytis_blight`, `healthy`, `pest_damage`, `rose_mosaic_virus`). Hidden folders and `__MACOSX` are ignored.

## Training

```bash
python -m Modules.training --data data/rose
```

This will:

1. Read the classes from the subfolders of `--data`.
2. Group copies of the same photo (same filename after removing suffixes such as `_aug3`, `_flip`, `(2)`,
   or identical bytes) and split whole groups 70/15/15 into train/val/test, stratified by class.
3. Fine-tune an ImageNet-pretrained MobileNetV2 in two stages and keep the checkpoint with the best
   validation Macro-F1.
4. Evaluate that checkpoint once on the test split.

Output in `model/<data folder>_<img size>_s<seed>/`, e.g. `model/rose_224_s0/`:

| File | Content |
|---|---|
| `best.pt` | `state_dict`, `classes`, `img_size`, training args |
| `split.json` | Classes and the train/val/test assignment of every image |
| `history.json` | Per-epoch loss and validation metrics, device, total time, peak memory |
| `test.json` | Test accuracy, Macro-F1, per-class precision/recall/F1, confusion matrix |

An existing output folder is never overwritten unless you pass `--overwrite`. Run
`python -m Modules.training --help` for all options.

### Training on fewer classes

Point `--data` at a folder that holds only the class folders you want; no code changes are needed.
On Windows, copy the folders; on macOS you can also use symlinks:

```bash
mkdir data/rose_binary
ln -s "$PWD/data/rose/Healthy" "$PWD/data/rose/botrytis blight" data/rose_binary/
python -m Modules.training --data data/rose_binary        # -> model/rose_binary_224_s0/
```

Macro-F1 is not comparable between class sets. Different class folders also give a different split,
so the test images differ from the 4-class run.

## Default hyperparameters (tune on val only)

- AdamW, cross-entropy, ImageNet normalization, batch size 32, input 224
- Stage 1: freeze the whole backbone, head lr 1e-3, 5 epochs
- Stage 2: unfreeze `features[14:]`, backbone lr 1e-5, head lr 1e-4, cosine schedule, up to 20 epochs,
  early stopping after 5 epochs without improvement
- BatchNorm running stats frozen by default (`--no-freeze-bn` to update them)

## Optional settings

- `--group-gap N`: keep photos taken N seconds apart or less in one split.
- `--class-weights`: weight the loss by inverse class frequency.
- `--holdout-day YYYYMMDD`: test on every photo taken on that day (date in the file name) and train and
  validate on the other days. Shows how the model copes with a day it never saw; see Addendum 4 of
  `OPTIMIZATION_LOG.md`.
- `--tune-bias`: after training, shift the class scores to maximize validation Macro-F1 (for two classes this
  moves the decision threshold); the shift is stored in the model and survives ONNX export.
- `--unfreeze-from 0 --lr-ft-backbone 1e-4`: fine-tune the whole network.

`OPTIMIZATION_LOG.md` lists what each of these changed, measured over 5 splits. Its commands were written
before the package layout; read `python training.py` as `python -m Modules.training` (and likewise for the
other modules).

## Checking the quality scores by eye

`analyze_failures` gives every image a brightness and a sharpness score, over the whole image and over the
leaf pixels only (`leaf_*`). To see what a score really measures, look at its extremes:

```bash
python -m Modules.quality_grid --data data/rose_binary_224     # -> model/quality_grid/rose_binary_224/
```

This writes `scores.csv` and, per score, `<score>_lowest.png` and `<score>_highest.png` with the 20 lowest and
highest images and their values. On this dataset the whole-image scores mostly follow the size of the leaf
(correlation 0.94 between brightness and the share of the frame the leaf fills).

## Running the models from Rust

`rust/` holds `rose-infer`, a single executable that runs the exported ONNX files on the CPU with ONNX Runtime
and repeats the Python preprocessing exactly. It needs a Rust toolchain; the first build downloads ONNX Runtime.

```bash
cd rust && cargo build --release && cd ..

# classify images (pre-resized, or raw: those are flattened onto black and resized first)
rust/target/release/rose-infer predict --model model/exp/final_160/p0/model_qat_int8.onnx leaf1.png leaf2.jpg

# same metrics as the Python code, on the test split listed in split.json next to the model
rust/target/release/rose-infer eval --model model/exp/final_160/p0/model_qat_int8.onnx

# forward-pass latency and memory (1 thread, 10 warm-up and 100 timed runs), optionally file to class
rust/target/release/rose-infer bench --model model/exp/final_160/p0/model_qat_int8.onnx --image leaf1.png
```

`cargo test --release` runs its unit tests. It gives the same predictions as Python on every INT8 model checked
and the same forward-pass time; what it saves is process memory and the Python installation (Addendum 5 of
`OPTIMIZATION_LOG.md`).

## Simulating a slower device (Windows)

`Modules.simulate_limits` times a model with `rose-infer bench` inside a Windows Job Object that pins it to one
logical core, caps that core's CPU time and caps memory. It approximates a slower device; it is not a phone
measurement. Only the mean over many back-to-back runs is meaningful under a CPU cap (the cap pauses the process,
which shows up in the median, p95 and max).

```bash
python -m Modules.simulate_limits --model model/final_160_p0/model_qat_int8.onnx \
    --image data/rose_binary_160/Healthy/leaf1.png --cpu-percent 25 --memory-mb 128 --out model/benchmarks_limits.csv
```

## Notes

- Device is chosen automatically: CUDA, then Apple MPS, then CPU (`--device` to force one).
- Single runs vary by a few Macro-F1 points; compare settings over several `--seed` values.
- The rose subset has 10 identical images stored under two different class folders; they are listed in
  `label_conflict_groups` in `split.json`.
