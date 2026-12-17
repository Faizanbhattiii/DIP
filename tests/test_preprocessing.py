"""Unit tests for preprocessing and HSV color analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.plantguard.color_analysis import analyze_hsv_colors, rgb_to_hsv, threshold_hsv
from src.plantguard.preprocessing import (
    apply_clahe_lab,
    apply_gaussian_filter,
    apply_median_filter,
    preprocess_image,
)


def test_preprocessing_preserves_original_and_aspect_ratio():
    # Rectangular non-square image (120 x 240)
    img = np.zeros((120, 240, 3), dtype=np.uint8)
    img[:, :, 1] = 160
    snapshot = img.copy()

    res = preprocess_image(img)
    assert np.array_equal(img, snapshot)
    assert res.resized_image.shape == (256, 256, 3)
    assert res.gaussian_image.shape == (256, 256, 3)
    assert res.median_image.shape == (256, 256, 3)
    assert res.clahe_image.shape == (256, 256, 3)
    assert res.selected_image.shape == (256, 256, 3)
    # Top/bottom should be letterbox-padded (valid_content_mask == 0)
    assert res.valid_content_mask[0, 128] == 0
    assert res.valid_content_mask[128, 128] == 255


def test_filters_and_clahe_handle_tiny_images():
    tiny = np.full((5, 5, 3), 120, dtype=np.uint8)
    g_img, _ = apply_gaussian_filter(tiny, kernel_size=9)
    m_img, _ = apply_median_filter(tiny, kernel_size=9)
    c_img = apply_clahe_lab(tiny, clip_limit=2.0, tile_grid_size=(8, 8))

    assert g_img.shape == (5, 5, 3) and g_img.dtype == np.uint8
    assert m_img.shape == (5, 5, 3) and m_img.dtype == np.uint8
    assert c_img.shape == (5, 5, 3) and c_img.dtype == np.uint8


def test_rgb_to_hsv_not_bgr_and_thresholding():
    # Pure RGB red = [255, 0, 0] -> OpenCV HSV H=0; pure RGB blue = [0, 0, 255] -> H=120
    red_rgb = np.full((16, 16, 3), [255, 0, 0], dtype=np.uint8)
    blue_rgb = np.full((16, 16, 3), [0, 0, 255], dtype=np.uint8)

    red_hsv = rgb_to_hsv(red_rgb)
    blue_hsv = rgb_to_hsv(blue_rgb)

    assert red_hsv[0, 0, 0] == 0
    assert blue_hsv[0, 0, 0] == 120

    mask = threshold_hsv(blue_hsv, [110, 200, 200], [130, 255, 255])
    assert set(np.unique(mask).tolist()) == {255}

    with pytest.raises(ValueError):
        rgb_to_hsv(np.zeros((16, 16), dtype=np.uint8))


def test_analyze_hsv_colors_returns_valid_stats(synthetic_leaf_bundle):
    rgb, leaf_mask, _ = synthetic_leaf_bundle
    res = analyze_hsv_colors(rgb, region_mask=leaf_mask)
    assert res.hsv_image.shape == rgb.shape
    assert res.tissue_proportions_percent["green_percent"] > 50.0
    assert res.channel_stats["hue"]["max"] >= res.channel_stats["hue"]["min"]
