"""Make picture grids of the images with the lowest and highest quality scores, to check the scores by eye.

Scores every image of a dataset folder with the measures of analyze_failures.py: brightness and sharpness
over the whole image, the share of the frame the leaf fills, and brightness and sharpness over the leaf
pixels only. It then writes one grid of the lowest-scoring and one of the highest-scoring images per measure,
each picture captioned with its score, class and file timestamp. If the low-sharpness grid does not look
blurry and the low-brightness grid does not look dark, the measure is not usable as a quality filter.

Output goes to model/quality_grid/<data folder>/ (or --out):
    scores.csv                 one row per image: path, class and every score
    <measure>_lowest.png       the --n lowest-scoring images, lowest first
    <measure>_highest.png      the --n highest-scoring images, highest first

Example:
    python -m Modules.quality_grid --data data/rose_binary_224
    python -m Modules.quality_grid --data data/rose_binary_224 --n 30 --cols 6
"""
import argparse
import csv
import os

from PIL import Image, ImageDraw

from .analyze_failures import image_stats, leaf_stats
from .training import class_name, find_class_dirs, photo_day, scan_images

MEASURES = ("brightness", "sharpness", "leaf_fraction", "leaf_brightness", "leaf_sharpness")
CAPTION_HEIGHT = 26  # pixels under each picture: two lines of the default PIL font


def score_images(root, size):
    """Score every image under a class-per-folder dataset.

    Args:
        root: dataset folder, one subfolder per class.
        size: side length the images are resized to before measuring.

    Returns:
        List of dicts with "path" (relative, POSIX), "class" and one key per measure in MEASURES.
    """
    class_dirs = find_class_dirs(root)
    classes = list(class_dirs)
    rows = []
    for rel, label in scan_images(root, class_dirs):
        path = os.path.join(root, rel)
        values = image_stats(path, size) + leaf_stats(path, size)
        rows.append({"path": rel, "class": classes[label],
                     **{name: round(float(v), 3) for name, v in zip(MEASURES, values)}})
    return rows


def caption(row, measure):
    """Two caption lines for one picture: the score, then the class and the time in the file name.

    Args:
        row: one dict from score_images.
        measure: the measure the grid is sorted by.

    Returns:
        The caption text, lines separated by a newline.
    """
    stem = os.path.splitext(row["path"].rsplit("/", 1)[-1])[0]
    day = photo_day(row["path"])
    when = stem[stem.index(day):] if day else stem[-15:]
    return f"{measure} {row[measure]:.3g}\n{class_name(row['class'])} {when}"


def make_grid(root, rows, measure, thumb=224, cols=5):
    """Draw the given images in reading order with a caption under each.

    Args:
        root: dataset folder the row paths are relative to.
        rows: dicts from score_images, in the order to draw them.
        measure: the measure whose score goes in the caption.
        thumb: side length of each picture in pixels.
        cols: pictures per line.

    Returns:
        PIL RGB image of the whole grid.
    """
    lines = -(-len(rows) // cols)  # ceiling division
    cell_h = thumb + CAPTION_HEIGHT
    grid = Image.new("RGB", (cols * thumb, lines * cell_h), (40, 40, 40))  # dark gray, so black images show
    draw = ImageDraw.Draw(grid)
    for i, row in enumerate(rows):
        x, y = i % cols * thumb, i // cols * cell_h
        with Image.open(os.path.join(root, row["path"])) as img:
            grid.paste(img.convert("RGB").resize((thumb, thumb)), (x, y))
        draw.multiline_text((x + 3, y + thumb + 1), caption(row, measure), fill=(255, 255, 255), spacing=1)
    return grid


def main():
    """Score the dataset, save the CSV and the lowest/highest grid of every measure."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/rose_binary_224", help="Folder whose subfolders are the classes.")
    ap.add_argument("--out", default=None, help="Default: model/quality_grid/<data folder>.")
    ap.add_argument("--size", type=int, default=224, help="Side length the scores are measured at.")
    ap.add_argument("--n", type=int, default=20, help="Pictures per grid.")
    ap.add_argument("--cols", type=int, default=5, help="Pictures per line.")
    ap.add_argument("--thumb", type=int, default=224, help="Side length of each picture in the grid.")
    args = ap.parse_args()

    root = os.path.abspath(args.data)
    if not os.path.isdir(root):
        raise SystemExit(f"Dataset folder not found: {root}")
    out = args.out or os.path.join("model", "quality_grid", os.path.basename(root))
    os.makedirs(out, exist_ok=True)

    rows = score_images(root, args.size)
    if not rows:
        raise SystemExit(f"No images found under {root}.")
    with open(os.path.join(out, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} images. Saved {os.path.join(out, 'scores.csv')}")

    for measure in MEASURES:
        ranked = sorted((r for r in rows if r[measure] == r[measure]), key=lambda r: r[measure])  # drop nan
        for end, chosen in (("lowest", ranked[:args.n]), ("highest", ranked[::-1][:args.n])):
            path = os.path.join(out, f"{measure}_{end}.png")
            make_grid(root, chosen, measure, args.thumb, args.cols).save(path)
            print(f"  {measure:15s} {end:7s} {chosen[0][measure]:8.3g} to {chosen[-1][measure]:8.3g}  {path}")


if __name__ == "__main__":
    main()
