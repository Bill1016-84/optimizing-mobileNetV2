"""Helpers that build tiny synthetic data for the tests (no real images, no downloads)."""
import os

import numpy as np
from PIL import Image

SIZE = 32  # model input side used in tests; MobileNetV2 accepts it and runs in milliseconds


def save_leaf(path, rng, blight=False, side=48):
    """Write a synthetic RGBA leaf like the real data: PNG bytes under a .jpg name, transparent black background.

    Args:
        path: output file path.
        rng: numpy random Generator.
        blight: if True, paint brown spots on the leaf.
        side: image side length in pixels.
    """
    rgba = np.zeros((side, side, 4), dtype=np.uint8)  # black, fully transparent
    lo, hi = side // 4, side - side // 4
    rgba[lo:hi, lo:hi, :3] = (40 + rng.integers(0, 30), 120 + rng.integers(0, 60), 40)
    rgba[lo:hi, lo:hi, 3] = 255
    if blight:
        for _ in range(4):
            y, x = rng.integers(lo, hi - 3, size=2)
            rgba[y:y + 3, x:x + 3, :3] = (110, 60, 20)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path, format="PNG")


def build_tiny_dataset(root, n_healthy=40, n_blight=20, seed=0):
    """Create <root>/Healthy and <root>/botrytis blight with timestamped names, 10 minutes apart.

    Args:
        root: dataset folder to create.
        n_healthy: number of healthy images.
        n_blight: number of blight images.
        seed: random seed for the images.

    Returns:
        root, as a string.
    """
    rng = np.random.default_rng(seed)
    index = 0
    for folder, count, blight in (("Healthy", n_healthy, False), ("botrytis blight", n_blight, True)):
        for _ in range(count):
            seconds = index * 600
            stamp = f"20241101_{seconds // 3600 % 24:02d}{seconds // 60 % 60:02d}{seconds % 60:02d}"
            save_leaf(os.path.join(root, folder, f"no_bg_IMG_{stamp}_{index}.jpg"), rng, blight)
            index += 1
    return str(root)
