"""Generate synthetic demonstration leaf images for smoke testing the DIP pipeline.

Note: These synthetic images are ONLY for verifying image processing, segmentation,
severity math, and report generation. They do NOT replace PlantVillage or PlantDoc
datasets for training disease classification models.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def _create_leaf_canvas(width: int = 320, height: int = 320, with_lesions: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic leaf image alongside reference leaf and lesion masks."""
    # Off-white textured studio-like background
    rng = np.random.default_rng(42)
    img = np.full((height, width, 3), 235, dtype=np.uint8)
    noise = rng.integers(-6, 7, size=(height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    leaf_mask = np.zeros((height, width), dtype=np.uint8)
    center = (width // 2, height // 2)
    axes = (int(width * 0.28), int(height * 0.36))
    cv2.ellipse(leaf_mask, center, axes, angle=-18, startAngle=0, endAngle=360, color=255, thickness=-1)
    # Add stem
    cv2.line(leaf_mask, (center[0] + 45, center[1] + 95), (center[0] + 75, center[1] + 135), 255, thickness=10)

    # Paint green leaf texture inside leaf_mask
    leaf_pixels = leaf_mask > 0
    img[leaf_pixels] = np.array([46, 138, 62], dtype=np.uint8)

    # Subtle midrib vein
    cv2.line(img, (center[0] - 42, center[1] - 90), (center[0] + 55, center[1] + 105), (72, 165, 82), thickness=3)

    lesion_mask = np.zeros((height, width), dtype=np.uint8)
    if with_lesions:
        # Brown and yellow symptomatic spots strictly inside the leaf
        spots = [
            ((center[0] - 25, center[1] - 20), (22, 16), (120, 74, 34)),
            ((center[0] + 22, center[1] + 18), (18, 24), (110, 66, 28)),
            ((center[0] - 8, center[1] + 42), (16, 12), (205, 178, 42)),
        ]
        for sc, sa, scolor in spots:
            spot_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.ellipse(spot_mask, sc, sa, angle=15, startAngle=0, endAngle=360, color=255, thickness=-1)
            spot_mask = cv2.bitwise_and(spot_mask, leaf_mask)
            lesion_mask = cv2.bitwise_or(lesion_mask, spot_mask)
            img[spot_mask > 0] = scolor

    return img, leaf_mask, lesion_mask


def generate_sample_assets(project_root: Path | None = None) -> list[Path]:
    """Write synthetic sample images and reference masks to data/sample_images and data/annotations."""
    root = project_root or Path(__file__).resolve().parent.parent
    sample_dir = root / "data" / "sample_images"
    leaf_ann_dir = root / "data" / "annotations" / "leaf_masks"
    lesion_ann_dir = root / "data" / "annotations" / "lesion_masks"

    sample_dir.mkdir(parents=True, exist_ok=True)
    leaf_ann_dir.mkdir(parents=True, exist_ok=True)
    lesion_ann_dir.mkdir(parents=True, exist_ok=True)

    created: list[Path] = []

    healthy_img, healthy_leaf, healthy_lesion = _create_leaf_canvas(with_lesions=False)
    p1 = sample_dir / "synthetic_healthy_leaf.png"
    Image.fromarray(healthy_img).save(p1)
    Image.fromarray(healthy_leaf).save(leaf_ann_dir / "synthetic_healthy_leaf.png")
    Image.fromarray(healthy_lesion).save(lesion_ann_dir / "synthetic_healthy_leaf.png")
    created.append(p1)

    sym_img, sym_leaf, sym_lesion = _create_leaf_canvas(with_lesions=True)
    p2 = sample_dir / "synthetic_symptomatic_leaf.png"
    Image.fromarray(sym_img).save(p2)
    Image.fromarray(sym_leaf).save(leaf_ann_dir / "synthetic_symptomatic_leaf.png")
    Image.fromarray(sym_lesion).save(lesion_ann_dir / "synthetic_symptomatic_leaf.png")
    created.append(p2)

    blank = np.full((256, 256, 3), 240, dtype=np.uint8)
    p3 = sample_dir / "synthetic_blank_control.png"
    Image.fromarray(blank).save(p3)
    created.append(p3)

    return created


if __name__ == "__main__":
    paths = generate_sample_assets()
    print("Generated synthetic sample files:")
    for p in paths:
        print(f"  - {p}")
