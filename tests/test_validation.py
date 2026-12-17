"""Unit tests for input & mask validation (`src/plantguard/validation.py`)."""

from __future__ import annotations

import numpy as np

from src.plantguard.validation import (
    validate_binary_mask,
    validate_file_metadata,
    validate_image_array,
)


def test_validate_file_metadata_cases():
    ok = validate_file_metadata("leaf.jpeg", 1024)
    assert ok.is_valid

    bad_ext = validate_file_metadata("leaf.gif", 1024)
    assert not bad_ext.is_valid

    empty = validate_file_metadata("leaf.png", 0)
    assert not empty.is_valid


def test_validate_image_array_bounds_and_dtype():
    valid = np.random.default_rng(0).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    assert validate_image_array(valid).is_valid

    too_small = np.zeros((16, 16, 3), dtype=np.uint8)
    assert not validate_image_array(too_small, min_dimension_px=32).is_valid

    wrong_dtype = np.zeros((64, 64, 3), dtype=np.float32)
    assert not validate_image_array(wrong_dtype).is_valid


def test_validate_binary_mask_strict():
    good = np.zeros((32, 32), dtype=np.uint8)
    good[5:15, 5:15] = 255
    assert validate_binary_mask(good, expected_shape=(32, 32)).is_valid

    non_binary = np.full((32, 32), 128, dtype=np.uint8)
    assert not validate_binary_mask(non_binary).is_valid

    empty = np.zeros((32, 32), dtype=np.uint8)
    assert not validate_binary_mask(empty, allow_empty=False).is_valid
    assert validate_binary_mask(empty, allow_empty=True).is_valid
