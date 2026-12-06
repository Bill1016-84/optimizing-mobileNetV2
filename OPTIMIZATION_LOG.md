# Optimization log

What was tried after the ONNX / INT8 tooling landed, what each step changed, and what it did not.
QAT is not covered here; it is still open.

## How results were measured

- Task: binary rose classification (`botrytis_blight` vs `healthy`), 1,725 images, pre-resized with
  `resize_images.py`, split with `--group-gap 2`.
- Every setting was trained on **5 different splits** (`--split-seed 0..4`, training seed 0). Numbers are the
  mean and sample standard deviation of the **test** metrics over those 5 runs.
- "Wins" counts on how many of the 5 splits a setting beat the baseline on test Macro-F1 (same split, paired).
- Latency: `benchmark.py`, 1 CPU thread, 100 runs, on an Apple Silicon Mac. Model only, no image decoding.
  These are not phone numbers.
- Caveat: the test split has about 84 blight images, so one split alone is uncertain by roughly +-10 recall
  points. Differences below about 0.02 Macro-F1 are within noise. Many settings were compared on the same
  test splits, so the best one is slightly optimistic.

Baseline command (defaults of `training.py`):

```bash
python training.py --data data/rose_binary_224 --group-gap 2 --split-seed K
```

## Summary

| Setting | Macro-F1 | Accuracy | Blight recall | Blight precision |
|---|---|---|---|---|
| Baseline (defaults) | 0.775 +- 0.036 | 0.812 | 0.630 +- 0.082 | 0.755 |
| Final, 224 px, fp32 | 0.822 +- 0.036 | 0.846 | 0.737 +- 0.037 | 0.781 |
| Final, 224 px, INT8 | 0.805 | - | 0.759 | - |
| Final, 160 px, fp32 | 0.814 +- 0.030 | 0.838 | 0.742 +- 0.048 | 0.754 |
| Final, 160 px, INT8 | 0.808 | - | 0.771 | - |

Final command:

```bash
python training.py --data data/rose_binary_224 --group-gap 2 \
    --unfreeze-from 0 --lr-ft-backbone 1e-4 --class-weights --tune-bias
# 160 px: --data data/rose_binary_160 --img-size 160
```

| Model file | Size | Median latency | Added memory |
|---|---|---|---|
| Baseline `best.pt` (PyTorch, 224) | 9.13 MB | 9.22 ms | 35.0 MB |
| 224 px ONNX fp32 | 8.88 MB | 4.36 ms | 37.2 MB |
| 224 px ONNX INT8 | 2.60 MB | 2.70 ms | 23.6 MB |
| 160 px ONNX fp32 | 8.88 MB | 3.09 ms | 29.2 MB |
| 160 px ONNX INT8 | 2.60 MB | 1.41 ms | 17.7 MB |

The 160 px INT8 model is about half the latency of the 224 px INT8 model and uses less memory, with
Macro-F1 above the 224 px fp32 baseline (0.808 vs 0.775).

## Steps

### 1. Evaluate on several splits (reliability)

- Change: no code; every comparison now uses `--split-seed 0..4`.
- Result: baseline Macro-F1 ranges from 0.743 to 0.825 and blight recall from 0.51 to 0.74 depending on the
  split alone. The earlier single-split figure (blight recall 0.51 on split 0) was the low end, not typical.
- Improved: trust in every number below. No effect on the model.

### 2. Decision threshold (`--tune-bias`)

- Change: after training, shift the class scores to maximize validation Macro-F1 and store the shift in the
  last layer's bias, so plain argmax uses it. Verified to survive ONNX export (100% agreement).
- Result on the baseline: Macro-F1 0.775 -> 0.782 (2/5 wins), blight recall 0.630 -> 0.680, blight precision
  0.755 -> 0.726. On 2 of 5 splits the best shift was 0.
- Improved: blight recall, at the cost of precision. Macro-F1 gain is within noise. Free: no retraining.

### 3. Class weights (`--class-weights`)

- Change: loss weighted by inverse class frequency (train has about 817 healthy vs 390 blight).
- Result on the baseline: Macro-F1 0.775 -> 0.782 (3/5 wins), blight recall 0.630 -> 0.661.
  On top of step 6: Macro-F1 0.811 -> 0.812 before tuning, 0.812 -> 0.822 with `--tune-bias`; blight recall
  0.682 -> 0.737 and its spread drops from +-0.141 to +-0.037.
- Improved: blight recall and its stability. Macro-F1 gain is small.

### 4. Crop to the leaf (`resize_images.py --crop-leaf`)

- Change: cut each image to a square around the non-transparent pixels before resizing. The leaf's bounding
  box is on average 68% of the frame side, so it gets about 1.5x more pixels.
- Result: Macro-F1 0.775 -> 0.781 with defaults (3/5 wins); 0.812 -> 0.802 on top of step 6.
- Improved: nothing measurable. Not used in the final setting. The option is kept for further tests.

### 5. Evaluate on the whole image instead of the centre crop

- Change (temporary flag, removed again): skip the 256 -> 224 centre crop for val/test.
- Result: Macro-F1 0.775 -> 0.756 (2/5 wins); with leaf crop 0.781 -> 0.764.
- Improved: nothing; it is worse. The centre crop matches the scale of the training crops
  (`RandomResizedCrop` keeps 70-100% of the area). Left as it was.

### 6. Fine-tune more of the network, with a higher learning rate

| `--unfreeze-from` | `--lr-ft-backbone` | Macro-F1 | Wins | Train time |
|---|---|---|---|---|
| 14 (default) | 1e-5 (default) | 0.782 | - | 24 s |
| 14 | 1e-4 | 0.795 | 4/5 | 27 s |
| 7 | 1e-5 | 0.787 | 4/5 | 36 s |
| 7 | 1e-4 | 0.802 | 4/5 | 32 s |
| 0 | 1e-4 | 0.812 | 5/5 | 56 s |
| 0 | 3e-4 | 0.721 | 0/5 | 30 s |

(All with `--tune-bias`.)

- Improved: accuracy; the largest single gain (+0.037 Macro-F1, better on all 5 splits).
- Cost: training time 24 s -> 56 s and peak process memory 607 MB -> 789 MB. Inference is unchanged.
- 3e-4 is too high.

### 7. Smaller input (160 px)

- Change: `resize_images.py --sizes 160`, train with `--img-size 160`.
- Result: with defaults 0.782 -> 0.768; with the final setting 0.822 -> 0.814.
- Improved: latency (INT8 2.70 ms -> 1.41 ms, fp32 4.36 ms -> 3.09 ms) and memory (INT8 23.6 MB -> 17.7 MB).
  File size is unchanged. Accuracy cost is within noise.

### 8. INT8 calibration (`quantize_int8.py --calib`, `--method`)

Mean INT8 test Macro-F1 over the 5 baseline models (fp32: 0.782):

| Calibration | INT8 Macro-F1 |
|---|---|
| 100 images, minmax (default) | 0.771 |
| 500 images, minmax | 0.770 |
| 100 images, percentile | 0.767 |

- Improved: nothing; the default is as good as the alternatives. ONNX Runtime's entropy method produced a
  byte-identical model to minmax here, so it is not offered.
- Over 5 models the INT8 cost is about 0.01-0.02 Macro-F1 (0.822 -> 0.805 at 224 px, 0.814 -> 0.808 at
  160 px), smaller than the 0.024 seen on the single earlier model.

### 9. Knowledge distillation (not implemented)

- Check: trained EfficientNetV2-S (about 20M parameters) with the final setting as a possible teacher.
- Result: Macro-F1 0.802 +- 0.061, below MobileNetV2's 0.822, at 4x the training time.
- A teacher that is not better than the student has nothing to teach, so distillation was not built.

### 10. Measurement and training time

- `history.json` now records `device`, `train_seconds`, `total_seconds`, `peak_memory_mb` (main process only,
  not DataLoader workers) and `gpu_memory_mb`.
- Found with it: after the last epoch the script waited about 60 s for DataLoader workers to stop (5 s per
  worker, 3 loaders x 4 workers) on macOS. Keeping the loaders referenced until exit avoids that.
- Improved: wall time of a default run 88 s -> 27 s on the Mac. Results are identical.

## Not done

- Width multiplier below 1.0: torchvision ships ImageNet weights only for width 1.0, and training from
  scratch on 1,200 images is not realistic. Would need another weight source (e.g. timm) and code changes.
- Structured pruning: needs an extra library and a fine-tuning pass; unstructured pruning does not make the
  ONNX model smaller or faster.
- Removing the images stored under two class folders: only 1 such image in the binary set (23 in the
  4-class set).
- QAT.
- Latency on a real low-end phone.

---

## Addendum: three-version comparison and implementation notes

Recorded: 2026-12-05 21:24 EST

This section was added after the log above and does not change it. It adds the original setup as a third
column and describes how each step is implemented.

### Versions

| Name | What it is | Command |
|---|---|---|
| Original | First version on `main`: 1080 px source images, no time grouping, PyTorch model only | `python training.py --data data/rose_binary` |
| Previous | Tooling from PR #1: images pre-resized to 224 px, `--group-gap 2`, default hyperparameters, ONNX and INT8 export | `python training.py --data data/rose_binary_224 --group-gap 2` |
| This branch | Final setting of this log, at 224 px and 160 px | see "Final command" above |

"Previous" is the row called "Baseline (defaults)" in the summary above.

### Accuracy (test, mean +- sample std over `--split-seed 0..4`)

| | Original | Previous | This branch, 224 px | This branch, 160 px |
|---|---|---|---|---|
| Macro-F1 | 0.771 +- 0.031 | 0.775 +- 0.036 | 0.822 +- 0.036 | 0.814 +- 0.030 |
| Accuracy | 0.812 | 0.812 | 0.846 | 0.838 |
| Blight recall | 0.610 +- 0.081 | 0.630 +- 0.082 | 0.737 +- 0.037 | 0.742 +- 0.048 |
| Blight precision | 0.768 | 0.755 | 0.781 | 0.754 |
| Training time (epochs only) | 55 s | 24 s | 49 s | 39 s |

### Deployed model

| | Original | Previous | This branch, 224 px | This branch, 160 px |
|---|---|---|---|---|
| Format | PyTorch fp32 | ONNX INT8 | ONNX INT8 | ONNX INT8 |
| File size | 9.13 MB | 2.60 MB | 2.60 MB | 2.60 MB |
| Median latency | 9.22 ms | 2.69 ms | 2.70 ms | 1.41 ms |
| Added memory | 35.0 MB | 22.9 MB | 23.6 MB | 17.7 MB |
| Macro-F1 of that file | 0.771 | 0.771 | 0.805 | 0.808 |

- Original -> Previous: accuracy is unchanged. The gain is in deployment (file about 3.5x smaller, latency
  about 3.4x lower) and in an honest split.
- Previous -> This branch: accuracy (Macro-F1 +0.047, blight recall +0.11). The 160 px variant also halves
  latency and lowers memory.

Limits of this comparison:

- The Original splits have no time grouping, so some test images have a near-identical photo in train
  (22 of 259 on split 0). Its accuracy is therefore somewhat inflated, and its test images differ from the
  other columns. A paired per-split comparison with Original is not meaningful.
- Latency and memory come from one model per column, measured on a Mac (see "How results were measured").
  The Previous column was measured on 2026-11-27 on an earlier model of the same architecture.
- The INT8 Macro-F1 of Previous (0.771) was measured on the default-setting models with `--tune-bias`
  applied (fp32 0.782); INT8 was not measured on the unshifted models.
- The Original run was repeated with this branch's code and default settings; a default run gives the same
  test metrics as the code on `main`.

### How each step is implemented

**Fine-tuning the whole network (step 6).** No new code. `--unfreeze-from 0` makes stage 2 train every
block of `model.features` instead of only `features[14:]`, and `--lr-ft-backbone 1e-4` raises the backbone
learning rate from 1e-5. Stage 1 (head only) and the frozen BatchNorm statistics are unchanged.

**Class weights (step 3), `training.py` in `main()` and `run_stage()`.** With `--class-weights`, the weight
of class `i` is `N / (K * count_i)`, counted on the train split only (`N` images, `K` classes). The weights
are passed to `nn.CrossEntropyLoss(weight=...)`. For this dataset that is about 1.55 for blight and 0.74 for
healthy, so a wrong blight image costs roughly twice as much as a wrong healthy one.

**Decision threshold (step 2), `tune_bias()` in `training.py`.** After training, the best checkpoint's raw
class scores are computed once for val and test (`predict_scores()`). For each class except the last, 61
offsets in [-3, 3] are tried and the one with the highest validation Macro-F1 is kept; ties keep the offset
closest to 0. For two classes this is the same as moving the 0.5 threshold. The offsets are then added to
the bias of the last linear layer (`classifier[1].bias`) and `best.pt` is saved again, with the offsets in
`bias_shift`. Because the shift lives in the weights, plain argmax applies it everywhere: `export_onnx.py`,
`quantize_int8.py` and `analyze_failures.py` need no change. `test.json` reports the shifted metrics and
keeps the unshifted ones under `before_bias_tuning`. Test data is never used to choose the offset.

**Smaller input (step 7).** No new code. `resize_images.py --sizes 160` writes `<data>_160/`, and
`--img-size 160` trains and exports at that size. The parameter count is the same, so the file size does not
change; the work per image drops with the pixel count (160^2 / 224^2 = 0.51).

**Leaf crop (step 4), `leaf_box()` in `resize_images.py`.** With `--crop-leaf`, the alpha channel is
thresholded (alpha >= 32 counts as leaf), its bounding box is grown to a square with a 5% margin on each
side, and the flattened RGB image is cut to that square before resizing. Parts of the square outside the
image are black. Output goes to `<data>_leaf_<size>/` so it never overwrites the uncropped copy.

**INT8 calibration (step 8), `quantize_int8.py`.** `--method` selects ONNX Runtime's `CalibrationMethod`
(`minmax` or `percentile`) and is passed to `quantize_static(calibrate_method=...)`. `--calib` already
existed. The default (`minmax`, 100 images) is unchanged.

**Time and memory recording (step 10), `peak_memory_mb()` in `training.py`.** Peak memory of the main
process comes from `resource.getrusage` (macOS reports bytes, Linux kilobytes) or, on Windows, from psutil's
`peak_wset`. GPU memory is `torch.cuda.max_memory_allocated()` on CUDA and
`torch.mps.driver_allocated_memory()` on MPS. These, the device name, the summed epoch time and the total
wall time are written to `history.json`. DataLoader worker processes are not included.

**Faster exit (step 10), `_LOADERS` in `training.py`.** The three DataLoaders are appended to a module-level
list. Without it they are destroyed when `main()` returns, which stops the persistent worker processes one
at a time; on the Mac each stop ran into a 5 s timeout (3 loaders x 4 workers = about 60 s). Held until the
interpreter exits, the workers are ended together. Only seen on macOS so far; not checked on Windows.

**Teacher check (step 9).** Not in the repository. `build_model()` was temporarily replaced by torchvision's
`efficientnet_v2_s` with the same two-layer head, and the unchanged training pipeline was run on the same
5 splits.

### Reproducing the tables

Each setting was run as below for `K` in 0..4, and the `test.json` files were averaged:

```bash
python training.py <setting flags> --split-seed K --out model/exp/<name>/pK
python summarize_runs.py "model/exp/<name>/p*"
```

`summarize_runs.py` prints the same mean, std and range; it does not read `before_bias_tuning`, so the
"before tuning" rows need those values taken from `test.json` by hand. The helper script used during the
experiments was a temporary file and is not in the repository.

---

## Addendum 2: quantization-aware training (QAT)

Recorded: 2026-12-05 22:32 EST

This closes the "QAT" item listed under "Not done". Short version: QAT removes most of the accuracy lost
when converting to INT8, but that loss was already small, so the INT8 model is at best slightly better
(160 px) or the same within noise (224 px). File size and latency do not change.

### What was run

`qat.py` (new) was run on the final models of this branch, the `--unfreeze-from 0 --lr-ft-backbone 1e-4
--class-weights --tune-bias` runs at 224 px and 160 px, on the same 5 splits, with its defaults
(5 epochs, learning rate 1e-5 for all layers). "PTQ" below is the existing post-training result from
`quantize_int8.py` on the same models. All numbers are on the test split, mean +- sample std over the 5 splits.

### Result

| Model | Macro-F1 | Accuracy | Blight recall | Blight precision |
|---|---|---|---|---|
| 224 px fp32, before QAT | 0.822 +- 0.036 | 0.846 | 0.737 +- 0.037 | 0.781 |
| 224 px INT8, PTQ | 0.805 +- 0.040 | 0.826 | 0.759 +- 0.034 | 0.726 |
| 224 px fp32, after QAT | 0.814 +- 0.027 | 0.847 | 0.663 +- 0.065 | 0.838 |
| 224 px INT8, QAT | 0.810 +- 0.030 | 0.840 | 0.683 +- 0.062 | 0.806 |
| 160 px fp32, before QAT | 0.814 +- 0.030 | 0.838 | 0.742 +- 0.048 | 0.754 |
| 160 px INT8, PTQ | 0.808 +- 0.037 | 0.829 | 0.771 +- 0.049 | 0.722 |
| 160 px fp32, after QAT | 0.825 +- 0.028 | 0.849 | 0.744 +- 0.084 | 0.782 |
| 160 px INT8, QAT | 0.821 +- 0.030 | 0.843 | 0.768 +- 0.086 | 0.755 |

INT8 QAT minus INT8 PTQ, Macro-F1 on the same split:

| Size | Mean difference | Std of difference | Splits where QAT is better |
|---|---|---|---|
| 224 px | +0.005 | 0.020 | 3 of 5 |
| 160 px | +0.013 | 0.011 | 5 of 5 |

Cost and deployment (split 0 model, 1 CPU thread on the Mac):

| | PTQ | QAT |
|---|---|---|
| Extra training time, 224 / 160 px | none | 155 s / 108 s |
| Peak memory during QAT, 224 / 160 px | - | 1495 MB / 1279 MB |
| INT8 file size | 2.60 MB | 2.58 MB |
| p95 latency, 224 / 160 px | 2.78 ms / 1.47 ms | 2.82 ms / 1.45 ms |

### What the numbers say

- **The conversion loss shrinks.** fp32 to INT8 costs 0.017 Macro-F1 with PTQ at 224 px and 0.004 with QAT;
  at 160 px it is 0.006 and 0.004. This is the effect QAT is meant to have.
- **At 160 px the INT8 model is a little better** (+0.013, all 5 splits), and at 0.821 it matches the
  224 px fp32 model. Most of that gain is already in the fp32 model after QAT (0.825 against 0.814), so it
  comes from the five extra low-learning-rate epochs and the re-tuned score shift as much as from the
  simulated rounding. No control run without fake quantization was made to separate the two.
- **At 224 px there is no clear gain** (+0.005, 3 of 5 splits, smaller than the spread). QAT removed the
  conversion loss but the fp32 model itself came out 0.008 lower, so the two cancel.
- **The error balance moves at 224 px.** Blight recall drops from 0.759 (PTQ) to 0.683 and precision rises
  from 0.726 to 0.806, with more spread between splits. If missing a diseased leaf is the costlier error,
  PTQ is the better 224 px model despite the similar Macro-F1. At 160 px recall is unchanged (0.771, 0.768).
- **Size and speed are the same**, as expected: both INT8 files have the same layers and 8-bit weights.

Conclusion: the best INT8 model so far is 160 px with QAT (0.821 Macro-F1, 2.58 MB, about 1.4 ms). For
224 px, QAT is not worth the extra step on this dataset.

### How it is implemented (`qat.py`)

1. Load `best.pt` and wrap it with `torch.ao.quantization.quantize_fx.prepare_qat_fx`. This merges each
   conv + BatchNorm pair into one module and inserts fake-quantize steps (round to 8 bits, convert back to
   float) on every weight and layer output. The settings in `qat_config()` copy `quantize_int8.py`: signed
   8-bit weights with one symmetric range per output channel, unsigned 8-bit activations with one range per
   layer.
2. Train with the loss the model was trained with (class weights are recomputed if the checkpoint used
   them), AdamW, cosine schedule, BatchNorm statistics frozen as in `training.py`. Range observers are
   switched off during validation so that validation images do not influence the ranges. The epoch with the
   best validation Macro-F1 (measured with fake quantization on) is kept.
3. If the checkpoint used `--tune-bias`, the score shift is tuned again on validation and added to the
   last layer, because the weights have moved. A first trial without this step lost blight recall on split 0
   (0.738 to 0.619).
4. `export_fp32()` switches fake quantization off, merges every conv + BatchNorm pair into a plain conv
   with `fuse_conv_bn_weights`, and exports a normal fp32 ONNX model (`model_qat.onnx`). An untrained
   prepared model exported this way matches the original to 5e-7. Without the explicit merge the BatchNorm
   layers stay separate in the ONNX file and the INT8 result is wrong.
5. `quantize_int8.quantize()` converts that file to INT8 (`model_qat_int8.onnx`) with the same static
   quantization and calibration images as PTQ. The step was moved out of `quantize_int8.main()` into a
   function so both scripts share it; `quantize_int8.py` behaves as before. The learned activation ranges
   are not carried over; ONNX Runtime calibrates them again.

On Apple MPS the fake-quantize operator is not implemented. `qat.py` sets `PYTORCH_ENABLE_MPS_FALLBACK=1`
so that this one operator runs on the CPU; one training step then takes about 0.7 s instead of 9 s on the
CPU alone. Not tested on CUDA or Windows.

### Limits

- Only one QAT setting was tried (5 epochs, lr 1e-5); other learning rates or epoch counts were not searched.
- Latency and memory are from one model on the Mac, not a phone.
- The first 224 px split-0 run crashed while writing `qat.json` (fixed) and was repeated; its numbers above
  are from the repeated run.

### Reproducing

```bash
python export_onnx.py --model model/exp/<name>/pK
python quantize_int8.py --model model/exp/<name>/pK    # PTQ, writes test_int8.json
python qat.py --model model/exp/<name>/pK              # QAT, writes test_qat_int8.json
```

---

## Addendum 3: all versions including QAT, with training time and memory of every step

Recorded: 2026-12-06 16:55 EST. The runs were made before this branch was split into one commit per change;
the code is that of the commit that adds `qat.py`.

Two parts. The first extends the tables of the first addendum with the QAT models of Addendum 2; the
Original, Previous and "This branch" columns are copied unchanged from there. The second gives the training
cost of every step. Nothing was re-run for this addendum.

### Deployed model (test, mean over `--split-seed 0..4`)

| | Original | Previous | This branch, 224 px | This branch, 160 px | QAT, 224 px | QAT, 160 px |
|---|---|---|---|---|---|---|
| Format | PyTorch fp32 | ONNX INT8 | ONNX INT8 | ONNX INT8 | ONNX INT8 | ONNX INT8 |
| Macro-F1 of that file | 0.771 | 0.771 | 0.805 | 0.808 | 0.810 | 0.821 |
| Accuracy | 0.812 | - | 0.826 | 0.829 | 0.840 | 0.843 |
| Blight recall | 0.610 | - | 0.759 | 0.771 | 0.683 | 0.768 |
| Blight precision | 0.768 | - | 0.726 | 0.722 | 0.806 | 0.755 |
| File size | 9.13 MB | 2.60 MB | 2.60 MB | 2.60 MB | 2.58 MB | 2.58 MB |
| Median latency | 9.22 ms | 2.69 ms | 2.70 ms | 1.41 ms | 2.71 ms | 1.41 ms |
| Added memory | 35.0 MB | 22.9 MB | 23.6 MB | 17.7 MB | 23.3 MB | 17.7 MB |
| Training time | 55 s | 24 s | 49 s | 39 s | 49 + 155 s | 39 + 108 s |

"-" means the value was not written down for that column. QAT training time is the fine-tuning time plus
the QAT time. QAT runs its fake-quantize operator on the CPU while fine-tuning runs fully on the GPU, so the
sum is only a rough total.

### Against the original

| | Original | QAT, 160 px | Change |
|---|---|---|---|
| Macro-F1 | 0.771 | 0.821 | +0.050 |
| Blight recall | 0.610 | 0.768 | +0.158 |
| File size | 9.13 MB | 2.58 MB | 3.5x smaller |
| Median latency | 9.22 ms | 1.41 ms | 6.5x lower |
| Added memory | 35.0 MB | 17.7 MB | 2.0x lower |

### Against the previous step of this branch (INT8 without QAT)

| Size | Macro-F1 | Blight recall | File size | Latency |
|---|---|---|---|---|
| 224 px | 0.805 -> 0.810 (within noise, QAT better on 3 of 5 splits) | 0.759 -> 0.683 | same | same |
| 160 px | 0.808 -> 0.821 (QAT better on 5 of 5 splits) | 0.771 -> 0.768 | same | same |

### What "latency" covers

The latency figures are the time for one forward pass of the model on one already prepared image: ONNX
Runtime (PyTorch for the Original column), 1 CPU thread, 10 warm-up runs, then 100 timed runs, on the Mac.
Reading the file, decoding, resizing and normalising the image are not included, and a phone will be
several times slower. They are useful for comparing the columns with each other, not as the speed of an app.

The limits listed in the first addendum (leakage in the Original splits, one model per column for latency
and memory) apply here as well.

### Training time and memory of every step

The earlier sections give training cost for only some steps. This table gives it for all of them, read from
the `history.json` (and `qat.json`) files of the runs already described above. No run was repeated. The runs
of steps 2 to 9 were made on 2026-12-05 while `training.py` was being changed on this branch, so they are
not all from exactly that code; the training code path they use is the same.

All rows: binary data, `--group-gap 2`, mean over `--split-seed 0..4`, device `mps`. Every row except
Original was trained with `--tune-bias`, and Macro-F1 is the value after tuning unless noted. "Paired"
compares Macro-F1 per split with the default run before tuning (0.775): mean difference, and on how many of
the 5 splits the row is better.

| Step | Setting (added to the defaults) | Macro-F1 | Blight recall | Paired vs default | Train time | Epochs | s / epoch | Process peak | GPU |
|---|---|---|---|---|---|---|---|---|---|
| - | Original (raw 1080 px images, gap 0) | 0.771 +- 0.031 | 0.610 | not comparable (other splits) | 55.3 s | 17.0 | 3.26 | 652 MB | 2413 MB |
| - | Default, before tuning | 0.775 +- 0.036 | 0.630 | - | 23.6 s | 15.0 | 1.57 | 607 MB | 1980 MB |
| 2 | `--tune-bias` | 0.782 +- 0.028 | 0.680 | +0.007, 2/5 | 23.6 s | 15.0 | 1.57 | 607 MB | 1980 MB |
| 3 | `--class-weights` | 0.781 +- 0.030 | 0.687 | +0.006, 2/5 | 31.1 s | 19.6 | 1.59 | 630 MB | 2369 MB |
| 4 | leaf crop | 0.780 +- 0.044 | 0.642 | +0.005, 3/5 | 31.2 s | 18.6 | 1.68 | 639 MB | 2351 MB |
| 5 | eval without centre crop | 0.765 +- 0.030 | 0.618 | -0.010, 2/5 | 20.6 s | 12.6 | 1.64 | 654 MB | 2345 MB |
| 5 | leaf crop + eval without centre crop | 0.754 +- 0.055 | 0.618 | -0.021, 2/5 | 21.0 s | 12.8 | 1.65 | 653 MB | 2152 MB |
| 6 | `--lr-ft-backbone 1e-4` | 0.795 +- 0.022 | 0.716 | +0.020, 4/5 | 26.8 s | 15.4 | 1.75 | 654 MB | 2346 MB |
| 6 | `--unfreeze-from 7` | 0.787 +- 0.034 | 0.680 | +0.012, 4/5 | 36.0 s | 16.2 | 2.21 | 611 MB | 2469 MB |
| 6 | `--unfreeze-from 7`, lr 1e-4 | 0.802 +- 0.057 | 0.692 | +0.027, 4/5 | 32.2 s | 15.4 | 2.07 | 712 MB | 2438 MB |
| 6 | `--unfreeze-from 0`, lr 1e-4 | 0.812 +- 0.033 | 0.704 | +0.037, 5/5 | 56.3 s | 16.4 | 3.43 | 789 MB | 4468 MB |
| 6 | `--unfreeze-from 0`, lr 3e-4 | 0.721 +- 0.022 | 0.570 | -0.053, 0/5 | 29.5 s | 10.0 | 2.95 | 787 MB | 4431 MB |
| 6 | `--unfreeze-from 0`, lr 1e-4, leaf crop | 0.802 +- 0.045 | 0.697 | +0.028, 4/5 | 54.8 s | 17.2 | 3.16 | 788 MB | 5058 MB |
| final | `--unfreeze-from 0`, lr 1e-4, `--class-weights` (224 px) | 0.822 +- 0.036 | 0.737 | +0.048, 5/5 | 48.9 s | 15.2 | 3.19 | 780 MB | 4472 MB |
| 7 | 160 px, defaults | 0.768 +- 0.057 | 0.659 | -0.007, 2/5 | 21.3 s | 17.6 | 1.22 | 664 MB | 1218 MB |
| 7 | 160 px, `--unfreeze-from 0`, lr 1e-4 | 0.807 +- 0.041 | 0.699 | +0.032, 4/5 | 36.0 s | 17.0 | 2.10 | 781 MB | 2485 MB |
| final | 160 px, final setting | 0.814 +- 0.030 | 0.742 | +0.039, 5/5 | 39.2 s | 18.6 | 2.11 | 780 MB | 2485 MB |
| 9 | Teacher EfficientNetV2-S | 0.802 +- 0.061 | 0.740 | +0.027, 4/5 | 193.4 s | 17.6 | 10.62 | 933 MB | 8907 MB |
| QAT | on final 224 px (INT8 file) | 0.810 +- 0.030 | 0.683 | see Addendum 2 | + 155 s | 5 | 31.0 | 1495 MB | 7563 MB |
| QAT | on final 160 px (INT8 file) | 0.821 +- 0.030 | 0.768 | see Addendum 2 | + 108 s | 5 | 21.6 | 1279 MB | 4391 MB |

Step 8 (INT8 calibration) involves no training, so it has no row. Step 10 changed only what is recorded and
how the process exits; its effect is on total wall time (88 s -> 27 s for a default run), not on the
columns above.

### Reading the training cost table

- **Seconds per epoch is the fair cost figure.** Total time also depends on when early stopping ends the
  run (10 to 20 epochs here). Example: class weights look 7 s slower in total but cost the same per epoch
  (1.59 against 1.57 s); the run simply stopped later.
- **Training the whole network is what costs.** It doubles time per epoch (1.57 -> 3.2-3.4 s) and GPU
  memory (about 2.0 -> 4.5 GB). `--unfreeze-from 7` is in between on time and no higher on memory.
- **Class weights and score-shift tuning are free** in time per epoch and memory.
- **160 px brings the cost back down:** 3.19 -> 2.11 s per epoch and GPU memory 4.5 -> 2.5 GB with the final
  setting.
- **QAT is the most expensive step per epoch** (21-31 s) because the fake-quantize operator runs on the CPU
  on this machine; on CUDA it should be much cheaper, which was not measured.
- **The Original is slow per epoch** (3.26 s with only the last blocks training) because it decodes and
  resizes 1080 px images every epoch.

### Notes and limits

- Step 5: the 0.756 quoted in step 5 above is the value before score-shift tuning; 0.765 here is after
  tuning. Both are below the default run measured the same way (0.775 before, 0.782 after).
- Process peak is the main process only; the 4 DataLoader workers are not included.
- GPU memory on MPS is what the driver holds at the end of the run. It only grows, so it is an upper bound,
  and it is not comparable with CUDA figures.
- Inference cost (file size, latency, added memory) is in the first part of this addendum; only ONNX export, INT8 and the input
  size change it.
