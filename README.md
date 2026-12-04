# rose-classification-optimization
Optimizing MobileNetV2 to work on low-end mobile devices classifying rose blight using an optimized dataset

## Layout

| Path | Purpose |
|---|---|
| `data/` | Datasets, one subfolder per class (not in git) |
| `training.py` | The whole training pipeline: split, fine-tune, test |
| `model/` | Trained models written by `training.py` (not in git) |

Everything runs with Python on macOS and Windows; there are no shell scripts.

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
python training.py --data data/rose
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
`python training.py --help` for all options.

### Training on fewer classes

Point `--data` at a folder that holds only the class folders you want; no code changes are needed.
On Windows, copy the folders; on macOS you can also use symlinks:

```bash
mkdir data/rose_binary
ln -s "$PWD/data/rose/Healthy" "$PWD/data/rose/botrytis blight" data/rose_binary/
python training.py --data data/rose_binary        # -> model/rose_binary_224_s0/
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
- `--tune-bias`: after training, shift the class scores to maximize validation Macro-F1 (for two classes this
  moves the decision threshold); the shift is stored in the model and survives ONNX export.
- `--unfreeze-from 0 --lr-ft-backbone 1e-4`: fine-tune the whole network.

`OPTIMIZATION_LOG.md` lists what each of these changed, measured over 5 splits.

## Notes

- Device is chosen automatically: CUDA, then Apple MPS, then CPU (`--device` to force one).
- Single runs vary by a few Macro-F1 points; compare settings over several `--seed` values.
- The rose subset has 10 identical images stored under two different class folders; they are listed in
  `label_conflict_groups` in `split.json`.
