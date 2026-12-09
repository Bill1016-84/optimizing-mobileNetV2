"""Summarise several training runs: mean, spread and range over seeds, with per-class recall.

Reads test.json from each model folder (one folder per seed, same data and settings) and prints one table.
Folder arguments may contain wildcards. --file picks another result file, e.g. test_qat_int8.json.

Example:
    python -m rose_blight.summarize_runs "model/rose_binary_224_224_s*"
    python -m rose_blight.summarize_runs "model/final_160_p*" --file test_qat_int8.json
"""
import argparse
import glob
import json
import os

import numpy as np


def load_metrics(folder, filename="test.json"):
    """Read the headline test metrics of one run.

    Args:
        folder: model folder containing the result file.
        filename: result file name (test.json, or e.g. test_qat_int8.json).

    Returns:
        Dict of metric name to value: accuracy, macro_f1 and recall_<class> for every class.
    """
    with open(os.path.join(folder, filename), encoding="utf-8") as f:
        test = json.load(f)
    metrics = {"accuracy": test["accuracy"], "macro_f1": test["macro_f1"]}
    for name, scores in test["per_class"].items():
        metrics[f"recall_{name}"] = scores["recall"]
    return metrics


def main():
    """Load every run given on the command line and print mean, std and range per metric."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="Model folders, one per seed (wildcards allowed).")
    ap.add_argument("--file", default="test.json", help="Result file to read in each folder.")
    args = ap.parse_args()

    folders = sorted({path for pattern in args.folders for path in glob.glob(pattern)})
    if not folders:
        raise SystemExit("No model folders matched.")
    runs = [load_metrics(f, args.file) for f in folders]
    print(f"{len(runs)} runs: " + ", ".join(os.path.basename(f) for f in folders))
    for name in runs[0]:
        values = np.array([run[name] for run in runs])
        std = values.std(ddof=1) if len(values) > 1 else float("nan")  # sample std; needs 2+ runs
        print(f"{name:28s} mean {values.mean():.4f}  std {std:.4f}  min {values.min():.4f}  max {values.max():.4f}")


if __name__ == "__main__":
    main()
