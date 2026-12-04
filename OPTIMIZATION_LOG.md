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
