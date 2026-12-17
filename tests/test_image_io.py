"""Unit tests for image loading (`src/plantguard/image_io.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.plantguard.image_io import load_image
from src.plantguard.validation import PlantGuardValidationError


def test_load_valid_jpeg_and_png(synthetic_leaf_bundle, save_image_file):
    rgb, _, _ = synthetic_leaf_bundle
    jpg_path = save_image_file(rgb, "leaf.jpg")
    png_path = save_image_file(rgb, "leaf.png")

    loaded_jpg = load_image(jpg_path)
    loaded_png = load_image(png_path)

    assert loaded_jpg.rgb_image.shape == (256, 256, 3)
    assert loaded_jpg.rgb_image.dtype == np.uint8
    assert loaded_jpg.channel_order == "RGB"
    assert loaded_jpg.original_width == 256
    assert loaded_jpg.original_height == 256
    assert loaded_png.extension == ".png"
    assert np.array_equal(loaded_png.rgb_image, loaded_png.original_rgb)


def test_load_grayscale_converts_to_3_channel_rgb(save_image_file):
    gray = np.tile(np.arange(0, 128, dtype=np.uint8), (128, 1))
    gray_path = save_image_file(gray, "gray_leaf.png", mode="L")

    loaded = load_image(gray_path)
    assert loaded.rgb_image.shape == (128, 128, 3)
    assert loaded.original_channels == 1
    assert any("grayscale" in w.lower() for w in loaded.warnings)


def test_load_rgba_composites_safely_to_rgb(save_image_file):
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)
    rgba[20:80, 20:80] = [30, 150, 40, 255]
    rgba_path = save_image_file(rgba, "alpha_leaf.png", mode="RGBA")

    loaded = load_image(rgba_path)
    assert loaded.rgb_image.shape == (100, 100, 3)
    assert loaded.had_alpha is True
    # Transparent border should become white [255, 255, 255]
    assert tuple(loaded.rgb_image[0, 0].tolist()) == (255, 255, 255)


def test_reject_corrupt_empty_and_unsupported_files(tmp_path: Path):
    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-a-valid-jpeg-stream")
    with pytest.raises(PlantGuardValidationError):
        load_image(corrupt)

    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(PlantGuardValidationError, match="empty"):
        load_image(empty)

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("hello", encoding="utf-8")
    with pytest.raises(PlantGuardValidationError, match="Unsupported file format"):
        load_image(unsupported)


def test_reject_oversized_and_uniform_warning(synthetic_leaf_bundle, save_image_file):
    rgb, _, _ = synthetic_leaf_bundle
    png_path = save_image_file(rgb, "leaf.png")
    tiny_limit_cfg = {
        "image": {
            "supported_extensions": [".png"],
            "max_upload_size_mb": 0.0001,
            "min_dimension_px": 32,
            "max_dimension_px": 6000,
        }
    }
    with pytest.raises(PlantGuardValidationError, match="exceeds maximum"):
        load_image(png_path, config=tiny_limit_cfg)

    blank = np.full((128, 128, 3), 200, dtype=np.uint8)
    blank_path = save_image_file(blank, "blank.png")
    loaded_blank = load_image(blank_path)
    assert any("blank or nearly uniform" in w.lower() for w in loaded_blank.warnings)
