"""Input and mask validation utilities for PlantGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DEFAULT_SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


class PlantGuardValidationError(ValueError):
    """Raised when an uploaded image, path, or mask fails validation."""


@dataclass
class ValidationResult:
    """Structured result from input validation checks."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


def validate_file_metadata(
    filename: str | None,
    file_size_bytes: int,
    supported_extensions: Iterable[str] = DEFAULT_SUPPORTED_EXTENSIONS,
    max_upload_size_mb: float = 15.0,
) -> ValidationResult:
    """Validate file presence, extension, and byte size before decoding."""
    errors: list[str] = []
    warnings: list[str] = []

    if not filename:
        errors.append("No filename provided. Please upload a valid image file.")
        return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

    ext = Path(filename).suffix.lower()
    allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in supported_extensions}
    if ext not in allowed:
        errors.append(
            f"Unsupported file format '{ext or 'none'}'. Supported formats: {', '.join(sorted(allowed))}."
        )

    if file_size_bytes <= 0:
        errors.append("Uploaded file is empty (0 bytes).")

    max_bytes = int(max_upload_size_mb * 1024 * 1024)
    if file_size_bytes > max_bytes:
        size_mb = file_size_bytes / (1024 * 1024)
        errors.append(
            f"File size ({size_mb:.2f} MB) exceeds maximum allowed limit ({max_upload_size_mb:.1f} MB)."
        )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metadata={"filename": Path(filename).name, "extension": ext, "file_size_bytes": file_size_bytes},
    )


def validate_image_array(
    image: np.ndarray | None,
    min_dimension_px: int = 32,
    max_dimension_px: int = 6000,
    uniform_std_threshold: float = 3.0,
) -> ValidationResult:
    """Validate decoded image array dimensions, dtype, channel structure, and uniformity."""
    errors: list[str] = []
    warnings: list[str] = []

    if image is None:
        errors.append("Decoded image is empty or unreadable.")
        return ValidationResult(is_valid=False, errors=errors)

    if not isinstance(image, np.ndarray):
        errors.append(f"Expected a NumPy image array, got {type(image).__name__}.")
        return ValidationResult(is_valid=False, errors=errors)

    if image.size == 0:
        errors.append("Image array contains zero pixels.")
        return ValidationResult(is_valid=False, errors=errors)

    if image.ndim not in (2, 3):
        errors.append(f"Unsupported image array dimensions: ndim={image.ndim}. Expected 2D or 3D array.")
        return ValidationResult(is_valid=False, errors=errors)

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]

    if channels not in (1, 3, 4):
        errors.append(f"Unsupported number of channels: {channels}. Expected 1, 3, or 4.")

    if height < min_dimension_px or width < min_dimension_px:
        errors.append(
            f"Image dimensions ({width}x{height}) are too small; minimum supported dimension is {min_dimension_px}px."
        )

    if height > max_dimension_px or width > max_dimension_px:
        errors.append(
            f"Image dimensions ({width}x{height}) exceed maximum allowed dimension ({max_dimension_px}px)."
        )

    if not np.issubdtype(image.dtype, np.uint8):
        errors.append(f"Unsupported image dtype '{image.dtype}'. Expected uint8.")

    if not errors:
        pixel_std = float(np.std(image.astype(np.float32)))
        if pixel_std < uniform_std_threshold:
            warnings.append(
                f"Image appears blank or nearly uniform (std={pixel_std:.2f} < {uniform_std_threshold:.2f}). "
                "Meaningful leaf segmentation and disease analysis may not be possible."
            )

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metadata={"width": int(width), "height": int(height), "channels": int(channels), "dtype": str(image.dtype)},
    )


def validate_binary_mask(
    mask: np.ndarray | None,
    expected_shape: tuple[int, int] | None = None,
    name: str = "mask",
    allow_empty: bool = False,
) -> ValidationResult:
    """Validate that a mask is 2D uint8 binary (values in {0, 255}) and matches expected shape."""
    errors: list[str] = []
    warnings: list[str] = []

    if mask is None or not isinstance(mask, np.ndarray):
        errors.append(f"{name} is missing or not a NumPy array.")
        return ValidationResult(is_valid=False, errors=errors)

    if mask.ndim != 2:
        errors.append(f"{name} must be a 2D array, got shape {mask.shape}.")
        return ValidationResult(is_valid=False, errors=errors)

    if expected_shape is not None and mask.shape != expected_shape:
        errors.append(f"{name} shape {mask.shape} does not match expected shape {expected_shape}.")

    if mask.dtype != np.uint8:
        errors.append(f"{name} must have dtype uint8, got {mask.dtype}.")

    unique_vals = set(np.unique(mask).tolist())
    if not unique_vals.issubset({0, 255}):
        errors.append(f"{name} must be strictly binary (0 and 255), found values: {sorted(unique_vals)[:10]}.")

    nonzero_count = int(np.count_nonzero(mask))
    if not allow_empty and nonzero_count == 0:
        errors.append(f"{name} is empty (0 foreground pixels).")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metadata={"shape": mask.shape, "foreground_pixels": nonzero_count},
    )
