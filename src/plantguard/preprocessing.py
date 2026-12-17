"""Digital image preprocessing module (resizing, noise reduction, CLAHE) for PlantGuard."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config.settings import load_config
from src.plantguard.validation import PlantGuardValidationError, validate_image_array

logger = logging.getLogger("plantguard.preprocessing")


@dataclass
class PreprocessingResult:
    """Structured container holding intermediate and selected preprocessed images."""

    original_image: np.ndarray
    resized_image: np.ndarray
    valid_content_mask: np.ndarray
    gaussian_image: np.ndarray
    median_image: np.ndarray
    clahe_image: np.ndarray
    selected_image: np.ndarray
    selected_method: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _normalize_odd_kernel(kernel_size: int, max_dim: int, minimum: int = 3) -> int:
    """Return a valid odd kernel size clamped safely to image dimensions."""
    k = max(minimum, int(kernel_size))
    if k % 2 == 0:
        k += 1
    limit = max(1, max_dim if max_dim % 2 == 1 else max_dim - 1)
    if k > limit:
        k = limit
    if k % 2 == 0:
        k = max(1, k - 1)
    return k


def resize_with_aspect_ratio(
    rgb_image: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
    preserve_aspect_ratio: bool = True,
    padding_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Resize RGB image to target (width, height), optionally letterboxing with padding mask.

    Returns:
        resized_rgb: Resized RGB uint8 image of shape (target_h, target_w, 3).
        valid_content_mask: Binary uint8 mask (255 inside content, 0 inside letterbox padding).
        meta: Dictionary documenting scale and padding offsets.
    """
    target_w, target_h = int(target_size[0]), int(target_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"Target dimensions must be positive, got {target_size}")

    src_h, src_w = rgb_image.shape[:2]

    if not preserve_aspect_ratio:
        interp = cv2.INTER_AREA if (target_w < src_w or target_h < src_h) else cv2.INTER_LINEAR
        resized = cv2.resize(rgb_image, (target_w, target_h), interpolation=interp)
        valid_mask = np.full((target_h, target_w), 255, dtype=np.uint8)
        return resized, valid_mask, {
            "original_size": [src_w, src_h],
            "working_size": [target_w, target_h],
            "preserve_aspect_ratio": False,
            "scale": [target_w / src_w, target_h / src_h],
            "padding": {"top": 0, "bottom": 0, "left": 0, "right": 0},
        }

    scale = min(target_w / src_w, target_h / src_h)
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    scaled = cv2.resize(rgb_image, (new_w, new_h), interpolation=interp)

    pad_left = (target_w - new_w) // 2
    pad_right = target_w - new_w - pad_left
    pad_top = (target_h - new_h) // 2
    pad_bottom = target_h - new_h - pad_top

    canvas = np.full((target_h, target_w, 3), padding_color, dtype=np.uint8)
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = scaled

    valid_mask = np.zeros((target_h, target_w), dtype=np.uint8)
    valid_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = 255

    return canvas, valid_mask, {
        "original_size": [src_w, src_h],
        "working_size": [target_w, target_h],
        "resized_content_size": [new_w, new_h],
        "preserve_aspect_ratio": True,
        "scale": float(scale),
        "padding": {
            "top": int(pad_top),
            "bottom": int(pad_bottom),
            "left": int(pad_left),
            "right": int(pad_right),
        },
    }


def apply_gaussian_filter(
    rgb_image: np.ndarray,
    kernel_size: int = 5,
    sigma: float = 0.0,
) -> tuple[np.ndarray, int]:
    """Apply Gaussian smoothing while preserving shape and RGB color order."""
    min_dim = min(rgb_image.shape[:2])
    k = _normalize_odd_kernel(kernel_size, max_dim=min_dim, minimum=1)
    if k == 1:
        return rgb_image.copy(), k
    filtered = cv2.GaussianBlur(rgb_image, (k, k), sigmaX=float(sigma))
    return filtered, k


def apply_median_filter(
    rgb_image: np.ndarray,
    kernel_size: int = 5,
) -> tuple[np.ndarray, int]:
    """Apply median filtering for impulse noise reduction."""
    min_dim = min(rgb_image.shape[:2])
    k = _normalize_odd_kernel(kernel_size, max_dim=min_dim, minimum=3)
    if k <= 1:
        return rgb_image.copy(), 1
    filtered = cv2.medianBlur(rgb_image, k)
    return filtered, k


def apply_clahe_lab(
    rgb_image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE strictly on the L (lightness) channel in CIE LAB space."""
    if clip_limit <= 0:
        raise ValueError(f"CLAHE clip_limit must be > 0, got {clip_limit}")
    grid_w = max(1, min(int(tile_grid_size[0]), rgb_image.shape[1]))
    grid_h = max(1, min(int(tile_grid_size[1]), rgb_image.shape[0]))

    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid_w, grid_h))
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
    rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(rgb_enhanced, dtype=np.uint8)


def preprocess_image(
    rgb_image: np.ndarray,
    config: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> PreprocessingResult:
    """Run the full preprocessing sequence without mutating the original image."""
    check = validate_image_array(rgb_image, min_dimension_px=8, max_dimension_px=10000)
    if not check.is_valid:
        raise PlantGuardValidationError(" ".join(check.errors))
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise PlantGuardValidationError(
            f"Preprocessing expects a 3-channel RGB image, got shape {rgb_image.shape}."
        )

    cfg = config or load_config()
    img_cfg = cfg.get("image", {})
    prep_cfg = {**cfg.get("preprocessing", {}), **(overrides or {})}

    working_size = tuple(img_cfg.get("working_size", [256, 256]))
    preserve_ar = bool(img_cfg.get("preserve_aspect_ratio", True))
    padding_color = tuple(int(c) for c in img_cfg.get("padding_color", [0, 0, 0]))

    original_copy = rgb_image.copy()
    resized, valid_mask, resize_meta = resize_with_aspect_ratio(
        original_copy,
        target_size=(int(working_size[0]), int(working_size[1])),
        preserve_aspect_ratio=preserve_ar,
        padding_color=(padding_color[0], padding_color[1], padding_color[2]),
    )

    gauss_k_req = int(prep_cfg.get("gaussian_kernel_size", 5))
    gauss_sigma = float(prep_cfg.get("gaussian_sigma", 0.0))
    median_k_req = int(prep_cfg.get("median_kernel_size", 5))
    clahe_clip = float(prep_cfg.get("clahe_clip_limit", 2.0))
    clahe_grid = tuple(int(x) for x in prep_cfg.get("clahe_tile_grid_size", [8, 8]))

    gaussian_img, actual_gauss_k = apply_gaussian_filter(resized, kernel_size=gauss_k_req, sigma=gauss_sigma)
    median_img, actual_median_k = apply_median_filter(resized, kernel_size=median_k_req)

    default_filter = str(prep_cfg.get("default_filter", "gaussian")).lower()
    if default_filter == "median":
        denoised_base = median_img
    elif default_filter == "none":
        denoised_base = resized.copy()
    else:
        default_filter = "gaussian"
        denoised_base = gaussian_img

    clahe_img = apply_clahe_lab(
        denoised_base,
        clip_limit=clahe_clip,
        tile_grid_size=(clahe_grid[0], clahe_grid[1]),
    )

    use_clahe = bool(prep_cfg.get("use_clahe_for_segmentation", False))
    selected_img = clahe_img.copy() if use_clahe else denoised_base.copy()
    selected_method = f"{default_filter}+clahe" if use_clahe else default_filter

    # Keep padding zeroed out on valid_content_mask borders so padding never becomes spurious signal.
    if preserve_ar:
        pad_mask_bool = valid_mask == 0
        if np.any(pad_mask_bool):
            for arr in (gaussian_img, median_img, clahe_img, selected_img):
                arr[pad_mask_bool] = padding_color

    metadata = {
        **resize_meta,
        "default_filter": default_filter,
        "gaussian_kernel_size": actual_gauss_k,
        "gaussian_sigma": gauss_sigma,
        "median_kernel_size": actual_median_k,
        "clahe_clip_limit": clahe_clip,
        "clahe_tile_grid_size": [clahe_grid[0], clahe_grid[1]],
        "use_clahe_for_segmentation": use_clahe,
        "selected_method": selected_method,
    }

    logger.debug("Preprocessing completed (%s) -> %s", selected_method, resize_meta["working_size"])

    return PreprocessingResult(
        original_image=original_copy,
        resized_image=resized,
        valid_content_mask=valid_mask,
        gaussian_image=gaussian_img,
        median_image=median_img,
        clahe_image=clahe_img,
        selected_image=selected_img,
        selected_method=selected_method,
        metadata=metadata,
    )
