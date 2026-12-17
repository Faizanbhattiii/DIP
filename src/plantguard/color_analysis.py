"""RGB-to-HSV conversion and explainable color analysis for PlantGuard."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import cv2
import numpy as np

from config.settings import load_config

logger = logging.getLogger("plantguard.color_analysis")


@dataclass
class ColorAnalysisResult:
    """Outputs of HSV conversion and tissue-color thresholding."""

    hsv_image: np.ndarray
    hsv_visual_rgb: np.ndarray
    green_mask: np.ndarray
    yellow_mask: np.ndarray
    brown_mask: np.ndarray
    dark_mask: np.ndarray
    channel_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    tissue_proportions_percent: dict[str, float] = field(default_factory=dict)
    thresholds_used: dict[str, Any] = field(default_factory=dict)


def rgb_to_hsv(rgb_image: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image explicitly to OpenCV HSV (H: 0..179, S: 0..255, V: 0..255)."""
    if not isinstance(rgb_image, np.ndarray) or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"rgb_to_hsv requires a 3-channel RGB array (H, W, 3), got {getattr(rgb_image, 'shape', None)}."
        )
    if rgb_image.dtype != np.uint8:
        raise ValueError(f"rgb_to_hsv requires uint8 dtype, got {rgb_image.dtype}.")
    return cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)


def threshold_hsv(
    hsv_image: np.ndarray,
    lower: Sequence[int],
    upper: Sequence[int],
) -> np.ndarray:
    """Threshold an HSV image and return a strict binary uint8 mask (0 or 255)."""
    if hsv_image.ndim != 3 or hsv_image.shape[2] != 3:
        raise ValueError(f"Expected 3-channel HSV image, got shape {hsv_image.shape}.")
    lower_arr = np.array([int(x) for x in lower], dtype=np.uint8)
    upper_arr = np.array([int(x) for x in upper], dtype=np.uint8)
    if lower_arr.shape != (3,) or upper_arr.shape != (3,):
        raise ValueError("HSV lower and upper bounds must each have 3 values [H, S, V].")
    mask = cv2.inRange(hsv_image, lower_arr, upper_arr)
    return np.where(mask > 0, np.uint8(255), np.uint8(0))


def create_hsv_visualization(hsv_image: np.ndarray) -> np.ndarray:
    """Create a false-color RGB visualization showing Hue mapped with full saturation/value."""
    hue_scaled = np.clip((hsv_image[:, :, 0].astype(np.float32) / 179.0) * 255.0, 0, 255).astype(np.uint8)
    # Use a perceptual colormap on Hue while preserving luminance contrast from Value.
    hue_bgr = cv2.applyColorMap(hue_scaled, cv2.COLORMAP_HSV)
    hue_rgb = cv2.cvtColor(hue_bgr, cv2.COLOR_BGR2RGB)
    # Modulate gently by Value so background/dark areas stay distinguishable.
    v_weight = np.clip(hsv_image[:, :, 2].astype(np.float32) / 255.0, 0.2, 1.0)[..., None]
    vis = np.clip(hue_rgb.astype(np.float32) * v_weight, 0, 255).astype(np.uint8)
    return vis


def compute_hsv_stats(
    hsv_image: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, float]]:
    """Compute per-channel HSV statistics globally or restricted to a binary mask."""
    if mask is not None:
        valid = mask > 0
        if not np.any(valid):
            return {
                ch: {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
                for ch in ("hue", "saturation", "value")
            }
        pixels = hsv_image[valid]
    else:
        pixels = hsv_image.reshape(-1, 3)

    stats: dict[str, dict[str, float]] = {}
    for idx, name in enumerate(("hue", "saturation", "value")):
        col = pixels[:, idx].astype(np.float32)
        stats[name] = {
            "mean": round(float(np.mean(col)), 2),
            "std": round(float(np.std(col)), 2),
            "min": round(float(np.min(col)), 2),
            "max": round(float(np.max(col)), 2),
        }
    return stats


def analyze_hsv_colors(
    rgb_image: np.ndarray,
    region_mask: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
    hsv_overrides: dict[str, Any] | None = None,
) -> ColorAnalysisResult:
    """Convert RGB image to HSV and analyze green, yellow, brown, and dark color regions."""
    cfg = config or load_config()
    hsv_cfg = {**cfg.get("hsv", {}), **(hsv_overrides or {})}

    hsv_img = rgb_to_hsv(rgb_image)
    hsv_vis = create_hsv_visualization(hsv_img)

    green_lower = hsv_cfg.get("green_leaf_lower", [25, 30, 25])
    green_upper = hsv_cfg.get("green_leaf_upper", [95, 255, 255])
    yellow_lower = hsv_cfg.get("yellow_chlorosis_lower", [15, 45, 50])
    yellow_upper = hsv_cfg.get("yellow_chlorosis_upper", [34, 255, 255])
    brown_lower = hsv_cfg.get("brown_lesion_lower", [5, 40, 20])
    brown_upper = hsv_cfg.get("brown_lesion_upper", [24, 255, 210])
    dark_lower = hsv_cfg.get("dark_necrotic_lower", [0, 0, 0])
    dark_upper = hsv_cfg.get("dark_necrotic_upper", [179, 255, 65])

    green_mask = threshold_hsv(hsv_img, green_lower, green_upper)
    yellow_mask = threshold_hsv(hsv_img, yellow_lower, yellow_upper)
    brown_mask = threshold_hsv(hsv_img, brown_lower, brown_upper)
    dark_mask = threshold_hsv(hsv_img, dark_lower, dark_upper)

    if region_mask is not None:
        mask_bin = np.where(region_mask > 0, np.uint8(255), np.uint8(0))
        green_mask = cv2.bitwise_and(green_mask, mask_bin)
        yellow_mask = cv2.bitwise_and(yellow_mask, mask_bin)
        brown_mask = cv2.bitwise_and(brown_mask, mask_bin)
        dark_mask = cv2.bitwise_and(dark_mask, mask_bin)
        denom = int(np.count_nonzero(mask_bin))
    else:
        mask_bin = None
        denom = int(hsv_img.shape[0] * hsv_img.shape[1])

    stats = compute_hsv_stats(hsv_img, mask=mask_bin)

    if denom > 0:
        proportions = {
            "green_percent": round(100.0 * float(np.count_nonzero(green_mask)) / denom, 2),
            "yellow_percent": round(100.0 * float(np.count_nonzero(yellow_mask)) / denom, 2),
            "brown_percent": round(100.0 * float(np.count_nonzero(brown_mask)) / denom, 2),
            "dark_percent": round(100.0 * float(np.count_nonzero(dark_mask)) / denom, 2),
        }
    else:
        proportions = {"green_percent": 0.0, "yellow_percent": 0.0, "brown_percent": 0.0, "dark_percent": 0.0}

    return ColorAnalysisResult(
        hsv_image=hsv_img,
        hsv_visual_rgb=hsv_vis,
        green_mask=green_mask,
        yellow_mask=yellow_mask,
        brown_mask=brown_mask,
        dark_mask=dark_mask,
        channel_stats=stats,
        tissue_proportions_percent=proportions,
        thresholds_used={
            "green_leaf": [list(green_lower), list(green_upper)],
            "yellow_chlorosis": [list(yellow_lower), list(yellow_upper)],
            "brown_lesion": [list(brown_lower), list(brown_upper)],
            "dark_necrotic": [list(dark_lower), list(dark_upper)],
        },
    )
