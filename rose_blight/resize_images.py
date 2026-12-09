"""Pre-resize a class-per-folder image dataset once, so training does not decode 1080px files every epoch.

Every image is flattened onto a black background using its alpha channel, resized to SIZE x SIZE and saved
as RGB PNG. Class folders and file names are kept
(training.py groups duplicate photos by file name). Output goes next to the input: <data>_<size>/.

With --crop-leaf the image is first cut to a square around the non-transparent pixels, so the leaf fills
the frame instead of sharing it with empty background. Output then goes to <data>_leaf_<size>/.

Example:
    python -m rose_blight.resize_images --data data/rose_binary --sizes 224 160
    python -m rose_blight.resize_images --data data/rose --sizes 224 --crop-leaf
"""
import argparse
import os
from collections import Counter

from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def find_images(root):
    """Return the sorted paths of all images under root.

    Args:
        root: dataset folder (one subfolder per class).

    Returns:
        List of image file paths.
    """
    paths = []
    for dirpath, _, files in os.walk(root):
        paths += [os.path.join(dirpath, f) for f in files if os.path.splitext(f)[1].lower() in IMG_EXTS]
    return sorted(paths)


def leaf_box(rgba, margin=0.05, min_alpha=32):
    """Return a square box around the visible pixels of an RGBA image.

    Args:
        rgba: PIL image in RGBA mode.
        margin: extra space on each side, as a fraction of the box side.
        min_alpha: pixels with alpha below this count as background.

    Returns:
        (left, top, right, bottom); may reach outside the image. None if nothing is visible.
    """
    box = rgba.getchannel("A").point(lambda a: 255 if a >= min_alpha else 0).getbbox()
    if box is None:
        return None
    left, top, right, bottom = box
    side = int(round(max(right - left, bottom - top) * (1 + 2 * margin)))
    left = (left + right - side) // 2
    top = (top + bottom - side) // 2
    return left, top, left + side, top + side


def resize_dataset(root, sizes, crop_leaf=False):
    """Resize every image under root to each size and write RGB PNGs to <root>_<size>/.

    Args:
        root: input dataset folder.
        sizes: list of output side lengths in pixels, e.g. [224, 160].
        crop_leaf: cut each image to a square around the leaf first; writes to <root>_leaf_<size>/.

    Returns:
        Dict of statistics: image count, original modes, original sizes, input bytes, output bytes per size.
    """
    root = os.path.normpath(root)
    stats = {"n": 0, "modes": Counter(), "sizes": Counter(), "in_bytes": 0, "out_bytes": Counter()}
    seen = set()
    for path in find_images(root):
        # Same relative path, new extension; two files that map to the same name would overwrite each other.
        rel = os.path.splitext(os.path.relpath(path, root))[0] + ".png"
        if rel.lower() in seen:
            raise SystemExit(f"Two files would both become {rel}; rename one.")
        seen.add(rel.lower())

        with Image.open(path) as img:
            stats["modes"][img.mode] += 1
            stats["sizes"][img.size] += 1
            # Flatten onto black using alpha (D-015): transparent pixels become black and faint edge pixels fade
            # out, instead of showing the stray colours stored under low alpha. RGB inputs get alpha 255 first.
            rgba = img.convert("RGBA")
            rgb = Image.alpha_composite(Image.new("RGBA", rgba.size, (0, 0, 0, 255)), rgba).convert("RGB")
            box = leaf_box(rgba) if crop_leaf else None
            if box is not None:
                rgb = rgb.crop(box)  # parts of the box outside the image are filled with black
        stats["in_bytes"] += os.path.getsize(path)
        stats["n"] += 1

        for size in sizes:
            out = os.path.join(f"{root}_leaf_{size}" if crop_leaf else f"{root}_{size}", rel)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            rgb.resize((size, size), Image.Resampling.LANCZOS).save(out)
            stats["out_bytes"][size] += os.path.getsize(out)
    return stats


def print_summary(stats, sizes):
    """Print what was found and how much space the resized copies take.

    Args:
        stats: dict returned by resize_dataset.
        sizes: the output sizes that were written.
    """
    print(f"Images: {stats['n']}")
    print("Original modes:", dict(stats["modes"]))
    print("Original sizes (most common):", stats["sizes"].most_common(3))
    print(f"Input: {stats['in_bytes'] / 1e6:.1f} MB")
    for size in sizes:
        print(f"Output {size}x{size}: {stats['out_bytes'][size] / 1e6:.1f} MB")


def main():
    """Parse arguments, resize the dataset and print the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/rose_binary", help="Folder whose subfolders are the classes.")
    ap.add_argument("--sizes", type=int, nargs="+", default=[224, 160], help="Output side lengths.")
    ap.add_argument("--crop-leaf", action="store_true",
                    help="Cut each image to a square around its non-transparent pixels before resizing.")
    args = ap.parse_args()
    if not os.path.isdir(args.data):
        raise SystemExit(f"Dataset folder not found: {args.data}")
    print_summary(resize_dataset(args.data, args.sizes, args.crop_leaf), args.sizes)


if __name__ == "__main__":
    main()
