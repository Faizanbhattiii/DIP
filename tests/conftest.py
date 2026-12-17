"""Shared synthetic fixtures for PlantGuard unit and integration tests."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def synthetic_leaf_bundle() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (rgb_image, gt_leaf_mask, gt_lesion_mask) with plain white background."""
    h, w = 256, 256
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    leaf_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(leaf_mask, (128, 128), (68, 88), 0, 0, 360, 255, -1)
    img[leaf_mask > 0] = np.array([40, 145, 55], dtype=np.uint8)

    lesion_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(lesion_mask, (115, 115), 18, 255, -1)
    cv2.circle(lesion_mask, (145, 145), 14, 255, -1)
    lesion_mask = cv2.bitwise_and(lesion_mask, leaf_mask)
    img[lesion_mask > 0] = np.array([125, 75, 30], dtype=np.uint8)

    return img, leaf_mask, lesion_mask


@pytest.fixture
def save_image_file(tmp_path: Path):
    """Factory fixture to save an RGB/L/RGBA NumPy array to disk."""
    def _save(arr: np.ndarray, filename: str, mode: str | None = None) -> Path:
        out = tmp_path / filename
        pil = Image.fromarray(arr, mode=mode) if mode else Image.fromarray(arr)
        pil.save(out)
        return out
    return _save
