"""Unit tests for severity calculation and exact boundary handling."""

from __future__ import annotations

import numpy as np
import pytest

from src.plantguard.severity import assign_severity_band, calculate_severity


@pytest.mark.parametrize(
    ("leaf_px", "affected_px", "expected_pct", "expected_band"),
    [
        (1000, 0, 0.0, "Low"),
        (1000, 50, 5.0, "Low"),
        (10000, 501, 5.01, "Moderate"),
        (1000, 200, 20.0, "Moderate"),
        (10000, 2001, 20.01, "High"),
        (1000, 400, 40.0, "High"),
        (1000, 401, 40.1, "Very High"),
        (1000, 1000, 100.0, "Very High"),
    ],
)
def test_severity_exact_boundaries(leaf_px: int, affected_px: int, expected_pct: float, expected_band: str):
    leaf_mask = np.zeros((100, 200), dtype=np.uint8)
    lesion_mask = np.zeros((100, 200), dtype=np.uint8)

    leaf_flat = leaf_mask.reshape(-1)
    lesion_flat = lesion_mask.reshape(-1)
    leaf_flat[:leaf_px] = 255
    lesion_flat[:affected_px] = 255

    res = calculate_severity(leaf_mask, lesion_mask, precision=2)
    assert res.available is True
    assert res.leaf_pixels == leaf_px
    assert res.affected_pixels == affected_px
    assert res.affected_area_percent == pytest.approx(expected_pct, abs=1e-6)
    assert res.severity_band == expected_band


def test_severity_excludes_outside_pixels_and_handles_failures():
    leaf_mask = np.zeros((50, 50), dtype=np.uint8)
    leaf_mask[10:30, 10:30] = 255  # 400 px
    lesion_mask = np.zeros((50, 50), dtype=np.uint8)
    lesion_mask[10:20, 10:20] = 255  # 100 px inside leaf
    lesion_mask[0:5, 0:5] = 255      # 25 px outside leaf

    res = calculate_severity(leaf_mask, lesion_mask)
    assert res.available is True
    assert res.affected_pixels == 100
    assert res.affected_area_percent == 25.0
    assert res.severity_band == "High"
    assert any("outside" in w.lower() for w in res.warnings)

    # Empty leaf mask -> Unavailable (never 0%!)
    empty_leaf = np.zeros((50, 50), dtype=np.uint8)
    res_empty = calculate_severity(empty_leaf, lesion_mask)
    assert res_empty.available is False
    assert res_empty.affected_area_percent is None
    assert res_empty.severity_band == "Unavailable"

    # None lesion mask (failed segmentation) -> Unavailable
    res_none = calculate_severity(leaf_mask, None)
    assert res_none.available is False
    assert res_none.severity_band == "Unavailable"

    # Mismatched shapes -> Unavailable
    res_mismatch = calculate_severity(leaf_mask, np.zeros((20, 20), dtype=np.uint8))
    assert res_mismatch.available is False

    with pytest.raises(ValueError):
        assign_severity_band(-1.0)
