"""Fine-tune MobileNetV2 on a class-per-folder image dataset.

Pipeline: scan classes -> group duplicates -> stratified train/val/test split
-> two-stage fine-tuning -> keep the best checkpoint by validation Macro-F1
-> evaluate it once on the test split.

Every subfolder of --data is one class (images may sit at any depth inside it).
Class names are the folder names in lowercase snake_case, sorted. To train on
other classes, point --data at a folder that holds only those class folders.

Outputs go to model/<data folder>_<img size>_s<seed>/ (or --out):
    best.pt        state_dict + classes + img_size + training args
    split.json     classes and the path/label/split of every image
    history.json   per-epoch loss and validation metrics, device, total time, peak memory
    test.json      test metrics of best.pt

Example:
    python -m Modules.training --data data/rose
    python -m Modules.training --data data/rose_binary --img-size 160 --seed 1
"""
import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# ImageNet normalization (matches the pretrained MobileNetV2 weights).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Strips common augmentation / copy suffixes from file stems, e.g.
# "IMG_0012_aug3", "leaf_rot90", "photo_flip", "img (2)", "img_copy".
AUG_SUFFIX_REGEX = (
    r"([_\-\s]*(aug(mented)?|rot(ate)?|flip(ped)?|hflip|vflip|bright(ness)?|"
    r"contrast|zoom|shift|crop|noise|blur|copy)[_\-]?\d*)+$|\s*\(\d+\)$"
)

SPLITS = ("train", "val", "test")

# Loaders stay referenced here until the interpreter exits. Dropping them at the end of main() stops the
# worker processes one by one, which can wait 5 s per worker (about a minute for 3 loaders x 4 workers).
_LOADERS = []


# ---------------------------------------------------------------- dataset scan

def class_name(folder):
    """'Rose Mosaic Virus' -> 'rose_mosaic_virus'."""
    return re.sub(r"[^a-z0-9]+", "_", folder.lower()).strip("_")


def is_image(filename):
    return os.path.splitext(filename)[1].lower() in IMG_EXTS


def find_class_dirs(root):
    """Return {class_name: folder} for every subfolder of root that contains images."""
    found = {}
    for entry in sorted(os.scandir(root), key=lambda e: e.name.lower()):
        if not entry.is_dir() or entry.name.startswith((".", "__")):  # hidden, __MACOSX
            continue
        if not any(is_image(f) for _, _, files in os.walk(entry.path, followlinks=True) for f in files):
            continue
        name = class_name(entry.name)
        if name in found:
            raise SystemExit(f"Folders '{found[name]}' and '{entry.name}' both map to class '{name}'.")
        found[name] = entry.name
    return dict(sorted(found.items()))


def scan_images(root, class_dirs):
    """Return [(relative POSIX path, class index)] so split files work on any OS."""
    records = []
    for label, folder in enumerate(class_dirs.values()):
        for dirpath, dirs, files in os.walk(os.path.join(root, folder), followlinks=True):
            dirs.sort()  # os.walk order depends on the filesystem; keep the split reproducible
            for f in sorted(files):
                if is_image(f):
                    rel = os.path.relpath(os.path.join(dirpath, f), root).replace(os.sep, "/")
                    records.append((rel, label))
    return records


# ---------------------------------------------------------------- grouped split

def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_images(root, records, group_gap=0):
    """Group copies of the same photo (same stem after removing augmentation
    suffixes, or identical bytes) so they never land in different splits.

    With group_gap > 0, photos taken at most that many seconds apart (from the
    YYYYMMDD_HHMMSS in the file name, in time order, across classes) are grouped
    too, because shots a second or two apart often show the same leaf."""
    parent = list(range(len(records)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_key = defaultdict(list)
    for i, (rel, _) in enumerate(records):
        folder, filename = rel.rsplit("/", 1)
        stem = re.sub(AUG_SUFFIX_REGEX, "", os.path.splitext(filename)[0].lower())
        by_key[("stem", folder.lower(), stem)].append(i)
        by_key[("md5", file_md5(os.path.join(root, rel)))].append(i)
    for idx in by_key.values():
        for j in idx[1:]:
            parent[find(j)] = find(idx[0])

    if group_gap > 0:
        stamps = {}  # image index -> time in seconds
        for i, (rel, _) in enumerate(records):
            m = re.search(r"(\d{8})_(\d{6})", rel.rsplit("/", 1)[1])
            try:
                stamps[i] = datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").timestamp()
            except (AttributeError, ValueError):  # no timestamp in the name, or not a valid date
                continue
        if not stamps:
            raise SystemExit("--group-gap needs file names with a YYYYMMDD_HHMMSS timestamp; found none.")
        by_time = sorted(stamps, key=stamps.get)
        for a, b in zip(by_time, by_time[1:]):  # link neighbours in time order
            if stamps[b] - stamps[a] <= group_gap:
                parent[find(a)] = find(b)

    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(records))]


def stratified_group_split(records, groups, ratios, seed):
    """Assign whole groups to train/val/test, stratified by each group's majority label."""
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    by_label = defaultdict(list)
    for g, idx in members.items():
        by_label[Counter(records[i][1] for i in idx).most_common(1)[0][0]].append(g)

    rng = random.Random(seed)
    assignment = {}
    for label in sorted(by_label):
        gs = sorted(by_label[label])
        rng.shuffle(gs)
        bounds = np.cumsum(ratios) * sum(len(members[g]) for g in gs)
        count = 0
        for g in gs:
            # Place the group by the position of its midpoint in the cumulative count.
            mid = count + len(members[g]) / 2
            assignment[g] = SPLITS[min(int(np.searchsorted(bounds, mid, side="right")), 2)]
            count += len(members[g])
    return [assignment[g] for g in groups]


def photo_day(rel):
    """Return the YYYYMMDD part of the YYYYMMDD_HHMMSS timestamp in a file name, or None if there is none."""
    m = re.search(r"(\d{8})_\d{6}", rel.rsplit("/", 1)[-1])
    return m.group(1) if m else None


def hold_out_day(records, groups, splits, day):
    """Move every photo taken on one day to the test split, so the model is tested on a day it never saw.

    A group with at least one photo from that day moves as a whole, so copies never straddle the split.

    Args:
        records: [(relative path, class index)] as returned by scan_images.
        groups: group id of every record.
        splits: split name of every record; must hold only "train" and "val".
        day: the day to hold out, as YYYYMMDD.

    Returns:
        New list of split names: "test" for the held-out groups, unchanged for the rest.
    """
    held = {g for (rel, _), g in zip(records, groups) if photo_day(rel) == day}
    if not held:
        days = sorted({d for rel, _ in records if (d := photo_day(rel))})
        raise SystemExit(f"--holdout-day {day}: no file name has that date. Days found: {', '.join(days) or 'none'}.")
    if len(held) == len(set(groups)):
        raise SystemExit(f"--holdout-day {day}: every image is from that day, nothing is left to train on.")
    return ["test" if g in held else s for g, s in zip(groups, splits)]


def read_path_list(path):
    """Read a text file with one relative image path per line (blank lines and '#' lines are skipped)."""
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip() and not line.startswith("#")}


def build_split(root, ratios, seed, group_gap=0, holdout_day=None, exclude_train=None):
    """Scan the dataset, group copies of the same photo and assign every image to train, val or test.

    Args:
        root: dataset folder, one subfolder per class.
        ratios: (train, val, test) shares; they need not sum to 1.
        seed: seed of the random assignment.
        group_gap: also group photos taken this many seconds apart or less (0 = off).
        holdout_day: YYYYMMDD; photos of that day become the test split and the others are divided
            into train and val in the train:val proportion of ratios. None = random test split.
        exclude_train: set of relative image paths to leave out of training. The split itself is made
            first and is the same as without this option; an excluded image that landed in train gets the
            split name "excluded" (not used by any loader), one in val or test stays where it is.

    Returns:
        Dict written to split.json: root, classes, settings and one item per image.
    """
    class_dirs = find_class_dirs(root)
    if len(class_dirs) < 2:
        raise SystemExit(f"Need at least 2 class folders with images under {root}, found {list(class_dirs)}.")
    classes = list(class_dirs)
    records = scan_images(root, class_dirs)
    groups = group_images(root, records, group_gap)
    if holdout_day is None:
        splits = stratified_group_split(records, groups, np.array(ratios) / sum(ratios), seed)
    else:
        # Split only the other days, into train and val; a test share of 0 leaves the test split empty.
        keep = [i for i, (rel, _) in enumerate(records) if photo_day(rel) != holdout_day]
        share = np.array([ratios[0], ratios[1], 0.0]) / (ratios[0] + ratios[1])
        kept = stratified_group_split([records[i] for i in keep], [groups[i] for i in keep], share, seed)
        splits = ["test"] * len(records)
        for i, s in zip(keep, kept):
            splits[i] = s
        splits = hold_out_day(records, groups, splits, holdout_day)
    if exclude_train:
        unknown = exclude_train - {rel for rel, _ in records}
        if unknown:
            raise SystemExit(f"--exclude-train: {len(unknown)} paths are not in {root}, e.g. {sorted(unknown)[0]}")
        splits = ["excluded" if s == "train" and rel in exclude_train else s
                  for (rel, _), s in zip(records, splits)]

    labels_per_group = defaultdict(set)
    for (_, label), g in zip(records, groups):
        labels_per_group[g].add(label)
    conflicts = sorted(g for g, ls in labels_per_group.items() if len(ls) > 1)
    items = [{"path": rel, "label": label, "group": g, "split": s}
             for (rel, label), g, s in zip(records, groups, splits)]
    return {"root": root, "classes": classes, "class_folders": class_dirs, "seed": seed,
            "ratios": list(ratios), "group_gap": group_gap, "holdout_day": holdout_day,
            "num_excluded_from_train": splits.count("excluded"), "num_groups": len(set(groups)),
            "label_conflict_groups": [[it["path"] for it in items if it["group"] == g] for g in conflicts],
            "items": items}


# ---------------------------------------------------------------- data loading

def eval_transform(size):
    return transforms.Compose([
        transforms.Resize(int(round(size * 256 / 224))),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def train_transform(size):
    """Moderate augmentation to control overfitting."""
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class ImageListDataset(Dataset):
    # Module-level class so DataLoader workers can pickle it on Windows/macOS (spawn).
    def __init__(self, root, items, transform):
        self.root = root
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        with Image.open(os.path.join(self.root, item["path"])) as img:
            return self.transform(img.convert("RGB")), item["label"]


def make_loader(split, subset, size, batch_size, workers):
    train = subset == "train"
    items = [it for it in split["items"] if it["split"] == subset]
    ds = ImageListDataset(split["root"], items, train_transform(size) if train else eval_transform(size))
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


# ---------------------------------------------------------------- model

def build_model(num_classes, pretrained=True, dropout=0.2):
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
    model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.last_channel, num_classes))
    return model


def set_trainable(model, stage, unfreeze_from):
    """Stage 1: only the head trains. Stage 2: also features[unfreeze_from:]."""
    for p in model.parameters():
        p.requires_grad = False
    trainable = [model.classifier] + (list(model.features[unfreeze_from:]) if stage == 2 else [])
    for module in trainable:
        for p in module.parameters():
            p.requires_grad = True


def freeze_bn_stats(model, stage, unfreeze_from, freeze_all_bn):
    """Call after model.train(): frozen blocks always keep their BatchNorm statistics;
    with freeze_all_bn the unfrozen blocks do too (recommended for small batches)."""
    for i, block in enumerate(model.features):
        if stage == 1 or i < unfreeze_from or freeze_all_bn:
            for m in block.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def load_model(path, map_location="cpu"):
    """Load a best.pt written by this script; returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(len(ckpt["classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def get_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------- metrics

def classification_metrics(y_true, y_pred, classes):
    k = len(classes)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    tp = np.diag(cm).astype(np.float64)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros(k), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(k), where=predicted > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros(k), where=denom > 0)
    return {
        "accuracy": float(tp.sum() / max(cm.sum(), 1)),
        "macro_f1": float(f1.mean()),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]),
                          "f1": float(f1[i]), "support": int(support[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }


@torch.no_grad()
def predict_scores(model, loader, device):
    """Return (true labels, class scores) of every image in the loader as numpy arrays."""
    model.eval()
    y_true, scores = [], []
    for x, y in loader:
        scores.append(model(x.to(device)).float().cpu().numpy())
        y_true.extend(y.tolist())
    return np.array(y_true), np.concatenate(scores)


def evaluate(model, loader, device, classes):
    y_true, scores = predict_scores(model, loader, device)
    return classification_metrics(y_true, scores.argmax(1), classes)


def tune_bias(y_true, scores, classes, limit=3.0, steps=61, rounds=2):
    """Find a per-class offset for the scores that maximizes Macro-F1 on the given (validation) data.

    For two classes this is the same as moving the 0.5 decision threshold. The last class stays at 0;
    the others are searched one at a time on a grid in [-limit, limit]. Ties keep the smallest change."""
    bias = np.zeros(len(classes))
    grid = sorted(np.linspace(-limit, limit, steps), key=abs)  # smallest shift first, so ties stay near 0
    for _ in range(rounds if len(classes) > 2 else 1):
        for c in range(len(classes) - 1):
            best_f1, best_delta = -1.0, 0.0
            for delta in grid:
                trial = bias.copy()
                trial[c] = delta
                f1 = classification_metrics(y_true, (scores + trial).argmax(1), classes)["macro_f1"]
                if f1 > best_f1 + 1e-9:
                    best_f1, best_delta = f1, delta
            bias[c] = best_delta
    return bias


def peak_memory_mb(device):
    """Return (peak memory of this process in MB, GPU memory in MB or None).

    DataLoader worker processes are not counted. On CUDA the GPU value is the peak allocation; on
    MPS it is what the driver holds now, which only grows during a run."""
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak /= (1 << 20) if sys.platform == "darwin" else (1 << 10)  # macOS reports bytes, Linux KB
    except ImportError:  # Windows
        import psutil
        peak = psutil.Process().memory_info().peak_wset / (1 << 20)
    gpu = None
    if device.type == "cuda":
        gpu = torch.cuda.max_memory_allocated() / (1 << 20)
    elif device.type == "mps":
        gpu = torch.mps.driver_allocated_memory() / (1 << 20)
    return round(peak, 1), None if gpu is None else round(gpu, 1)


# ---------------------------------------------------------------- training

def run_stage(stage, model, loaders, device, args, state, classes):
    set_trainable(model, stage, args.unfreeze_from)
    if stage == 1:
        epochs = args.epochs_head
        groups = [{"params": model.classifier.parameters(), "lr": args.lr_head}]
    else:
        epochs = args.epochs_ft
        groups = [{"params": [p for p in model.features.parameters() if p.requires_grad],
                   "lr": args.lr_ft_backbone},
                  {"params": model.classifier.parameters(), "lr": args.lr_ft_head}]
    optimizer = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(weight=state["class_weights"], label_smoothing=args.label_smoothing)

    stale = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        freeze_bn_stats(model, stage, args.unfreeze_from, args.freeze_bn)
        total, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            n += x.size(0)
        scheduler.step()

        val = evaluate(model, loaders["val"], device, classes)
        state["history"].append({"stage": stage, "epoch": epoch, "train_loss": total / max(n, 1),
                                 "val_macro_f1": val["macro_f1"], "val_accuracy": val["accuracy"],
                                 "val_recall": {c: v["recall"] for c, v in val["per_class"].items()},
                                 "seconds": time.time() - t0})
        print(f"[stage {stage}] epoch {epoch:2d}/{epochs}  loss {total / max(n, 1):.4f}  "
              f"val macro-F1 {val['macro_f1']:.4f}  acc {val['accuracy']:.4f}")

        if val["macro_f1"] > state["best_f1"]:
            state["best_f1"] = val["macro_f1"]
            state["best"] = {"stage": stage, "epoch": epoch}
            torch.save({"state_dict": model.state_dict(), "classes": classes, "img_size": args.img_size,
                        "val_macro_f1": val["macro_f1"], "stage": stage, "epoch": epoch,
                        "args": vars(args)}, os.path.join(args.out, "best.pt"))
            stale = 0
        else:
            stale += 1
            if stage == 2 and args.patience > 0 and stale >= args.patience:
                print(f"Early stopping stage 2 after {stale} epochs without improvement.")
                break


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/rose", help="Folder whose subfolders are the classes.")
    ap.add_argument("--out", default=None, help="Default: model/<data folder>_<img size>_s<seed>.")
    ap.add_argument("--overwrite", action="store_true", help="Replace an existing output folder.")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--split-seed", type=int, default=0, help="Seed of the train/val/test split.")
    ap.add_argument("--group-gap", type=float, default=0,
                    help="Also keep photos taken this many seconds apart or less in one split, using the "
                         "YYYYMMDD_HHMMSS in the file names (0 = off).")
    ap.add_argument("--holdout-day", default=None, metavar="YYYYMMDD",
                    help="Test on every photo taken on this day (date in the file name) and train and validate "
                         "on the other days, to see how the model copes with a day it never saw. --split-seed "
                         "then only changes the train/val division.")
    ap.add_argument("--exclude-train", default=None, metavar="LIST.txt",
                    help="Text file with one relative image path per line; those images are left out of "
                         "training only. The split is unchanged, so val and test are the same as without it.")
    ap.add_argument("--seed", type=int, default=0, help="Seed of the training run.")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-ft", type=int, default=20)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-ft-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-ft-head", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--class-weights", action="store_true",
                    help="Weight the loss by inverse class frequency, so rare classes count as much as common ones.")
    ap.add_argument("--tune-bias", action="store_true",
                    help="After training, shift the class scores to maximize validation Macro-F1 (for two "
                         "classes: move the decision threshold) and store the shift in the model's last layer.")
    ap.add_argument("--unfreeze-from", type=int, default=14,
                    help="Index into model.features (0-18) from which blocks are unfrozen in stage 2.")
    ap.add_argument("--no-freeze-bn", dest="freeze_bn", action="store_false",
                    help="Let BatchNorm statistics update in the unfrozen blocks.")
    ap.add_argument("--patience", type=int, default=5, help="Early stopping in stage 2 (0 disables).")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu.")
    args = ap.parse_args()
    started = time.time()

    root = os.path.abspath(args.data)
    if not os.path.isdir(root):
        raise SystemExit(f"Dataset folder not found: {root}")
    args.out = args.out or os.path.join("model", f"{os.path.basename(root)}_{args.img_size}_s{args.seed}")
    if os.path.exists(os.path.join(args.out, "best.pt")):
        if not args.overwrite:
            raise SystemExit(f"{args.out} already has a model; pass --overwrite or choose --out.")
        shutil.rmtree(args.out)
    os.makedirs(args.out, exist_ok=True)

    # 1) Split.
    exclude = read_path_list(args.exclude_train) if args.exclude_train else None
    split = build_split(root, args.ratios, args.split_seed, args.group_gap, args.holdout_day, exclude)
    classes = split["classes"]
    write_json(os.path.join(args.out, "split.json"), split)
    print(f"Classes ({len(classes)}): " + ", ".join(f"{c} <- '{d}'" for c, d in split["class_folders"].items()))
    for s in SPLITS:
        counts = Counter(classes[it["label"]] for it in split["items"] if it["split"] == s)
        print(f"  {s:5s}: {sum(counts.values()):5d}  " + "  ".join(f"{c}={counts.get(c, 0)}" for c in classes))
    if split["label_conflict_groups"]:
        print(f"WARNING: {len(split['label_conflict_groups'])} identical images appear in more than one "
              f"class folder; see 'label_conflict_groups' in {args.out}/split.json.")

    # 2) Train.
    set_seed(args.seed)
    device = get_device(args.device)
    loaders = {s: make_loader(split, s, args.img_size, args.batch_size, args.workers) for s in SPLITS}
    _LOADERS.append(loaders)
    model = build_model(len(classes)).to(device)
    state = {"best_f1": -1.0, "best": None, "history": [], "class_weights": None}
    if args.class_weights:
        counts = Counter(it["label"] for it in split["items"] if it["split"] == "train")
        weights = [sum(counts.values()) / (len(classes) * counts[i]) for i in range(len(classes))]
        state["class_weights"] = torch.tensor(weights, dtype=torch.float32, device=device)
        print("Class weights: " + "  ".join(f"{c}={w:.2f}" for c, w in zip(classes, weights)))
    print(f"Device: {device}  output: {args.out}")
    run_stage(1, model, loaders, device, args, state, classes)
    run_stage(2, model, loaders, device, args, state, classes)

    # 3) Test the best checkpoint once. Tune hyperparameters on val only.
    best_path = os.path.join(args.out, "best.pt")
    best, ckpt = load_model(best_path, map_location=device)
    best = best.to(device)
    y_test, test_scores = predict_scores(best, loaders["test"], device)
    test = classification_metrics(y_test, test_scores.argmax(1), classes)
    if args.tune_bias:
        y_val, val_scores = predict_scores(best, loaders["val"], device)
        bias = tune_bias(y_val, val_scores, classes)
        # Adding the shift to the last layer's bias makes plain argmax use it, also after ONNX export.
        best.classifier[1].bias.data += torch.tensor(bias, dtype=torch.float32, device=device)
        ckpt.update(state_dict=best.state_dict(), bias_shift=bias.tolist())
        torch.save(ckpt, best_path)
        tuned = classification_metrics(y_test, (test_scores + bias).argmax(1), classes)
        tuned["bias_shift"] = bias.tolist()
        tuned["before_bias_tuning"] = test
        test = tuned
        print("Score shift: " + "  ".join(f"{c}={b:+.2f}" for c, b in zip(classes, bias)) +
              f"  (test macro-F1 before: {test['before_bias_tuning']['macro_f1']:.4f})")
    write_json(os.path.join(args.out, "test.json"), test)

    peak_mb, gpu_mb = peak_memory_mb(device)
    write_json(os.path.join(args.out, "history.json"),
               {"best": state["best"], "best_val_macro_f1": state["best_f1"], "device": str(device),
                "train_seconds": sum(h["seconds"] for h in state["history"]),
                "total_seconds": time.time() - started, "peak_memory_mb": peak_mb, "gpu_memory_mb": gpu_mb,
                "args": vars(args), "history": state["history"]})
    print(f"Best val macro-F1 {state['best_f1']:.4f} at {state['best']}")
    print(f"Total {time.time() - started:.0f} s  peak memory {peak_mb} MB" +
          ("" if gpu_mb is None else f"  GPU memory {gpu_mb} MB"))
    print(f"Test macro-F1 {test['macro_f1']:.4f}  acc {test['accuracy']:.4f}  " +
          "  ".join(f"{c}:{v['recall']:.3f}" for c, v in test["per_class"].items()))
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()
