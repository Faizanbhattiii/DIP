"""Experimental severity estimation from validated leaf and candidate lesion masks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.plantguard.validation import validate_binary_mask

logger = logging.getLogger("plantguard.severity")


EXPERIMENTAL_SEVERITY_DISCLAIMER = (
    "Affected-area percentage and severity bands are experimental image-based estimates of visible "
    "candidate symptoms only. They do not measure biological disease severity and are not universal "
    "agricultural standards."
)


@dataclass
class SeverityResult:
    """Structured result for affected-area percentage and experimental severity band."""

    available: bool
    leaf_pixels: int | None
    affected_pixels: int | None
    affected_area_percent: float | None
    severity_band: str
    formula: str = "(Infected Pixels / Total Leaf Pixels) * 100"
    disclaimer: str = EXPERIMENTAL_SEVERITY_DISCLAIMER
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of severity results."""
        return {
            "available": self.available,
            "leaf_pixels": self.leaf_pixels,
            "affected_pixels": self.affected_pixels,
            "affected_area_percent": self.affected_area_percent,
            "severity_band": self.severity_band,
            "formula": self.formula,
            "disclaimer": self.disclaimer,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def assign_severity_band(affected_percent: float) -> str:
    """Assign experimental severity band with exact project-defined boundaries.

    Boundaries:
        0% - 5.00%          -> Low
        > 5.00% - 20.00%    -> Moderate
        > 20.00% - 40.00%   -> High
        > 40.00%            -> Very High
    """
    if affected_percent < 0.0 or np.isnan(affected_percent):
        raise ValueError(f"Affected percentage must be non-negative, got {affected_percent}.")
    if affected_percent <= 5.0:
        return "Low"
    if affected_percent <= 20.0:
        return "Moderate"
    if affected_percent <= 40.0:
        return "High"
    return "Very High"


def _normalize_input_mask(mask: np.ndarray | None, name: str) -> tuple[np.ndarray | None, list[str]]:
    """Validate mask array and reject ambiguous non-binary dtypes/values safely."""
    if mask is None:
        return None, [f"{name} is unavailable (None)."]
    if not isinstance(mask, np.ndarray):
        return None, [f"{name} must be a NumPy array, got {type(mask).__name__}."]
    if mask.ndim != 2:
        return None, [f"{name} must be a 2D array, got shape {mask.shape}."]
    if mask.dtype == np.bool_:
        return np.where(mask, np.uint8(255), np.uint8(0)), []
    if np.issubdtype(mask.dtype, np.integer):
        unique_vals = set(np.unique(mask).tolist())
        if unique_vals.issubset({0, 1}):
            return np.where(mask > 0, np.uint8(255), np.uint8(0)), []
        if unique_vals.issubset({0, 255}) and mask.dtype == np.uint8:
            return mask, []
    return mask, []


def calculate_severity(
    leaf_mask: np.ndarray | None,
    lesion_mask: np.ndarray | None,
    precision: int = 2,
) -> SeverityResult:
    """Compute affected leaf area percentage strictly inside `leaf_mask`.

    If leaf or lesion segmentation failed / produced invalid masks, returns `available=False`
    instead of misleadingly reporting 0%.
    """
    norm_leaf, leaf_norm_errs = _normalize_input_mask(leaf_mask, "leaf_mask")
    norm_lesion, lesion_norm_errs = _normalize_input_mask(lesion_mask, "lesion_mask")

    if leaf_norm_errs or lesion_norm_errs:
        errors = leaf_norm_errs + lesion_norm_errs
        return SeverityResult(
            available=False,
            leaf_pixels=None,
            affected_pixels=None,
            affected_area_percent=None,
            severity_band="Unavailable",
            errors=errors,
            warnings=["Severity estimation skipped because segmentation masks are unavailable or invalid."],
        )

    assert norm_leaf is not None and norm_lesion is not None

    leaf_check = validate_binary_mask(norm_leaf, name="leaf_mask", allow_empty=False)
    if not leaf_check.is_valid:
        return SeverityResult(
            available=False,
            leaf_pixels=None,
            affected_pixels=None,
            affected_area_percent=None,
            severity_band="Unavailable",
            errors=leaf_check.errors,
            warnings=["Severity estimation cannot run without a valid, non-empty leaf mask."],
        )

    lesion_check = validate_binary_mask(
        norm_lesion,
        expected_shape=norm_leaf.shape,
        name="lesion_mask",
        allow_empty=True,
    )
    if not lesion_check.is_valid:
        return SeverityResult(
            available=False,
            leaf_pixels=int(np.count_nonzero(norm_leaf)),
            affected_pixels=None,
            affected_area_percent=None,
            severity_band="Unavailable",
            errors=lesion_check.errors,
            warnings=["Severity estimation failed because the lesion mask is invalid or mismatched."],
        )

    warnings: list[str] = []
    outside_pixels = int(np.count_nonzero(cv2.bitwise_and(norm_lesion, cv2.bitwise_not(norm_leaf))))
    if outside_pixels > 0:
        warnings.append(
            f"Excluded {outside_pixels} candidate lesion pixels outside the leaf mask boundary."
        )

    intersected_lesion = cv2.bitwise_and(norm_lesion, norm_leaf)
    total_leaf_pixels = int(np.count_nonzero(norm_leaf))
    affected_pixels = int(np.count_nonzero(intersected_lesion))

    raw_percent = (float(affected_pixels) / float(total_leaf_pixels)) * 100.0
    # Clamp strictly for floating-point safety (0..100).
    clamped_percent = max(0.0, min(100.0, raw_percent))

    # Determine band using exact unrounded percentage so boundary tests (5.00 vs 5.01) hold cleanly.
    band = assign_severity_band(clamped_percent)
    display_percent = round(clamped_percent, precision)

    logger.info(
        "Severity calculated: %d / %d = %.4f%% (%s)",
        affected_pixels,
        total_leaf_pixels,
        clamped_percent,
        band,
    )

    return SeverityResult(
        available=True,
        leaf_pixels=total_leaf_pixels,
        affected_pixels=affected_pixels,
        affected_area_percent=display_percent,
        severity_band=band,
        warnings=warnings,
        errors=[],
    )
