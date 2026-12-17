"""Unit tests for leaf and lesion segmentation modules."""

from __future__ import annotations

import cv2
import numpy as np

from src.plantguard.leaf_segmentation import segment_leaf
from src.plantguard.lesion_segmentation import segment_lesions


def test_leaf_segmentation_extracts_synthetic_leaf(synthetic_leaf_bundle):
    rgb, _, _ = synthetic_leaf_bundle
    res = segment_leaf(rgb)

    assert res.success is True
    assert res.leaf_mask.shape == rgb.shape[:2]
    assert set(np.unique(res.leaf_mask).tolist()).issubset({0, 255})
    assert res.leaf_pixel_count > 5000
    assert res.bounding_box is not None


def test_leaf_segmentation_fails_on_blank_image():
    blank = np.full((256, 256, 3), 210, dtype=np.uint8)
    res = segment_leaf(blank)

    assert res.success is False
    assert res.leaf_pixel_count == 0
    assert np.count_nonzero(res.leaf_mask) == 0
    assert len(res.errors) > 0


def test_leaf_segmentation_warns_on_multiple_components():
    img = np.full((256, 256, 3), 240, dtype=np.uint8)
    cv2.circle(img, (70, 128), 38, (40, 150, 50), -1)
    cv2.circle(img, (185, 128), 35, (40, 150, 50), -1)

    res = segment_leaf(img)
    assert res.success is True
    assert any("multiple" in w.lower() or "significant" in w.lower() for w in res.warnings)


def test_lesion_segmentation_restricted_to_leaf_mask(synthetic_leaf_bundle):
    rgb, leaf_mask, _ = synthetic_leaf_bundle
    # Paint a brown spot OUTSIDE the leaf mask (top-left background)
    poisoned = rgb.copy()
    poisoned[10:40, 10:40] = [120, 70, 25]

    lesion_res = segment_lesions(poisoned, leaf_mask=leaf_mask)
    assert lesion_res.success is True
    assert lesion_res.lesion_mask is not None
    assert lesion_res.lesion_mask.shape == leaf_mask.shape
    assert set(np.unique(lesion_res.lesion_mask).tolist()).issubset({0, 255})
    # Zero pixels allowed outside leaf_mask
    outside = cv2.bitwise_and(lesion_res.lesion_mask, cv2.bitwise_not(leaf_mask))
    assert np.count_nonzero(outside) == 0
    # Synthetic brown spots inside leaf must be detected
    assert lesion_res.lesion_pixel_count > 200


def test_lesion_segmentation_rejects_empty_or_mismatched_leaf_mask(synthetic_leaf_bundle):
    rgb, _, _ = synthetic_leaf_bundle
    empty_leaf = np.zeros(rgb.shape[:2], dtype=np.uint8)
    res_empty = segment_lesions(rgb, leaf_mask=empty_leaf)
    assert res_empty.success is False
    assert res_empty.lesion_mask is None

    wrong_shape = np.full((64, 64), 255, dtype=np.uint8)
    res_mismatch = segment_lesions(rgb, leaf_mask=wrong_shape)
    assert res_mismatch.success is False
    assert res_mismatch.lesion_mask is None
