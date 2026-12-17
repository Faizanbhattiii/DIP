"""Safe image loading and RGB normalization for PlantGuard."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config.settings import load_config
from src.plantguard.validation import (
    DEFAULT_SUPPORTED_EXTENSIONS,
    PlantGuardValidationError,
    validate_file_metadata,
    validate_image_array,
)

logger = logging.getLogger("plantguard.image_io")


@dataclass
class LoadedImage:
    """Container holding a safely loaded RGB image, preserved original copy, and metadata."""

    rgb_image: np.ndarray
    original_rgb: np.ndarray
    filename: str
    extension: str
    file_size_bytes: int
    original_width: int
    original_height: int
    original_mode: str
    original_channels: int
    had_alpha: bool = False
    warnings: list[str] = field(default_factory=list)
    channel_order: str = "RGB"

    def to_metadata_dict(self) -> dict[str, Any]:
        """Return JSON-serializable metadata without image arrays."""
        return {
            "filename": self.filename,
            "extension": self.extension,
            "file_size_bytes": self.file_size_bytes,
            "original_width": self.original_width,
            "original_height": self.original_height,
            "original_mode": self.original_mode,
            "original_channels": self.original_channels,
            "had_alpha": self.had_alpha,
            "channel_order": self.channel_order,
            "warnings": list(self.warnings),
        }


def _pil_to_rgb_array(pil_img: Image.Image) -> tuple[np.ndarray, str, int, bool]:
    """Convert a PIL image safely into a 3-channel RGB uint8 NumPy array."""
    original_mode = pil_img.mode
    transposed = ImageOps.exif_transpose(pil_img)
    had_alpha = "A" in transposed.getbands() or (
        transposed.mode == "P" and "transparency" in transposed.info
    )

    if transposed.mode in ("RGBA", "LA") or had_alpha:
        rgba = transposed.convert("RGBA")
        original_channels = 4
        # Composite transparent areas onto a clean white background so leaf edges remain clear.
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        composited = Image.alpha_composite(background, rgba).convert("RGB")
        arr = np.asarray(composited, dtype=np.uint8)
    elif transposed.mode in ("L", "1", "I;16", "I", "F"):
        gray = transposed.convert("L")
        original_channels = 1
        arr = np.asarray(gray.convert("RGB"), dtype=np.uint8)
    else:
        rgb = transposed.convert("RGB")
        original_channels = len(transposed.getbands()) if transposed.getbands() else 3
        arr = np.asarray(rgb, dtype=np.uint8)

    return np.ascontiguousarray(arr, dtype=np.uint8), original_mode, original_channels, had_alpha


def load_image(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
    config: dict[str, Any] | None = None,
) -> LoadedImage:
    """Load an image from disk, raw bytes, or a file-like object into validated RGB uint8 format.

    Raises:
        PlantGuardValidationError: When file format, size, or decoded image contents are invalid.
    """
    cfg = config or load_config()
    img_cfg = cfg.get("image", {})
    supported_exts = img_cfg.get("supported_extensions", DEFAULT_SUPPORTED_EXTENSIONS)
    max_upload_mb = float(img_cfg.get("max_upload_size_mb", 15.0))
    min_dim = int(img_cfg.get("min_dimension_px", 32))
    max_dim = int(img_cfg.get("max_dimension_px", 6000))
    uniform_thresh = float(img_cfg.get("uniform_std_threshold", 3.0))

    raw_bytes: bytes
    resolved_name: str

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise PlantGuardValidationError(f"Image file not found: {path}")
        resolved_name = filename or path.name
        raw_bytes = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        raw_bytes = bytes(source)
        resolved_name = filename or "uploaded_image.png"
    elif hasattr(source, "getvalue"):
        raw_bytes = bytes(source.getvalue())
        resolved_name = filename or getattr(source, "name", "uploaded_image.png")
    elif hasattr(source, "read"):
        if hasattr(source, "seek"):
            try:
                source.seek(0)
            except Exception:
                pass
        raw_bytes = source.read()
        resolved_name = filename or getattr(source, "name", "uploaded_image.png")
    else:
        raise PlantGuardValidationError(f"Unsupported image source type: {type(source).__name__}")

    meta_check = validate_file_metadata(
        filename=resolved_name,
        file_size_bytes=len(raw_bytes),
        supported_extensions=supported_exts,
        max_upload_size_mb=max_upload_mb,
    )
    if not meta_check.is_valid:
        raise PlantGuardValidationError(" ".join(meta_check.errors))

    try:
        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img.load()
            rgb_arr, original_mode, original_channels, had_alpha = _pil_to_rgb_array(pil_img)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.warning("Failed to decode image '%s': %s", resolved_name, exc)
        raise PlantGuardValidationError(
            f"Could not decode '{Path(resolved_name).name}'. The file may be corrupted or not a valid image."
        ) from exc

    arr_check = validate_image_array(
        rgb_arr,
        min_dimension_px=min_dim,
        max_dimension_px=max_dim,
        uniform_std_threshold=uniform_thresh,
    )
    if not arr_check.is_valid:
        raise PlantGuardValidationError(" ".join(arr_check.errors))

    warnings = list(meta_check.warnings) + list(arr_check.warnings)
    if original_channels == 1:
        warnings.append("Input image was grayscale and was converted to a 3-channel RGB representation.")
    if had_alpha:
        warnings.append("Input image contained an alpha channel and was composited onto a white RGB background.")

    height, width = rgb_arr.shape[:2]
    ext = Path(resolved_name).suffix.lower()

    logger.info(
        "Loaded image '%s' (%dx%d, mode=%s, bytes=%d)",
        Path(resolved_name).name,
        width,
        height,
        original_mode,
        len(raw_bytes),
    )

    return LoadedImage(
        rgb_image=rgb_arr,
        original_rgb=rgb_arr.copy(),
        filename=Path(resolved_name).name,
        extension=ext,
        file_size_bytes=len(raw_bytes),
        original_width=width,
        original_height=height,
        original_mode=original_mode,
        original_channels=original_channels,
        had_alpha=had_alpha,
        warnings=warnings,
    )
