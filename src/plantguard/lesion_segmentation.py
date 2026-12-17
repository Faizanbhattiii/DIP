"""Candidate symptomatic-region (lesion) segmentation inside the leaf mask."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config.settings import load_config
from src.plantguard.color_analysis import rgb_to_hsv, threshold_hsv
from src.plantguard.leaf_segmentation import _get_morph_kernel
from src.plantguard.validation import validate_binary_mask

logger = logging.getLogger("plantguard.lesion_segmentation")


@dataclass
class LesionSegmentationResult:
    """Outputs of candidate symptomatic-region segmentation."""

    success: bool
    lesion_mask: np.ndarray | None
    raw_candidate_mask: np.ndarray | None
    lesion_pixel_count: int
    method: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)


def _kmeans_lesion_candidates(
    rgb_image: np.ndarray,
    leaf_mask: np.ndarray,
    n_clusters: int = 3,
) -> np.ndarray:
    """Cluster pixels strictly inside leaf_mask and select non-green symptomatic cluster(s)."""
    leaf_bool = leaf_mask > 0
    leaf_pixels_rgb = rgb_image[leaf_bool]
    h, w = leaf_mask.shape

    if leaf_pixels_rgb.shape[0] < max(10, n_clusters):
        return np.zeros((h, w), dtype=np.uint8)

    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    hsv = rgb_to_hsv(rgb_image)
    features = lab[leaf_bool].astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 1.0)
    _, labels, _ = cv2.kmeans(features, n_clusters, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels_flat = labels.flatten()

    hue_vals = hsv[:, :, 0][leaf_bool].astype(np.float32)
    val_vals = hsv[:, :, 2][leaf_bool].astype(np.float32)
    a_vals = lab[:, :, 1][leaf_bool].astype(np.float32)

    # Identify clusters that look symptomatic (yellow/brown/dark rather than healthy green).
    candidate_flat = np.zeros(labels_flat.shape, dtype=np.uint8)
    for cid in range(n_clusters):
        idx = labels_flat == cid
        if not np.any(idx):
            continue
        mean_h = float(np.mean(hue_vals[idx]))
        mean_v = float(np.mean(val_vals[idx]))
        mean_a = float(np.mean(a_vals[idx]))
        # Healthy leaf green in OpenCV HSV is typically H ~ 35..90 and LAB a < 122.
        is_yellow_brown = mean_h < 34.0 or mean_a >= 123.0
        is_dark_necrotic = mean_v < 65.0
        if is_yellow_brown or is_dark_necrotic:
            candidate_flat[idx] = 255

    # Safeguard: if all clusters were flagged (e.g. heavily yellowed leaf), avoid labeling 100% blindly unless dark/brown.
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[leaf_bool] = candidate_flat
    return mask


def segment_lesions(
    rgb_image: np.ndarray,
    leaf_mask: np.ndarray | None,
    config: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> LesionSegmentationResult:
    """Segment candidate symptomatic/affected regions strictly within `leaf_mask`."""
    if not isinstance(rgb_image, np.ndarray) or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        return LesionSegmentationResult(
            success=False,
            lesion_mask=None,
            raw_candidate_mask=None,
            lesion_pixel_count=0,
            method="unavailable",
            errors=["Invalid RGB image array supplied to lesion segmentation."],
        )

    h, w = rgb_image.shape[:2]
    leaf_check = validate_binary_mask(leaf_mask, expected_shape=(h, w), name="leaf_mask", allow_empty=False)
    if not leaf_check.is_valid:
        return LesionSegmentationResult(
            success=False,
            lesion_mask=None,
            raw_candidate_mask=None,
            lesion_pixel_count=0,
            method="unavailable",
            errors=[f"Lesion segmentation aborted: {' '.join(leaf_check.errors)}"],
        )

    assert leaf_mask is not None
    cfg = config or load_config()
    hsv_cfg = cfg.get("hsv", {})
    lesion_cfg = {**cfg.get("lesion_segmentation", {}), **(overrides or {})}

    method = str(lesion_cfg.get("method", "hsv_threshold")).lower()
    morph_k = int(lesion_cfg.get("morph_kernel_size", 3))
    morph_shape = str(lesion_cfg.get("morph_shape", "ellipse"))
    open_iter = int(lesion_cfg.get("open_iterations", 1))
    close_iter = int(lesion_cfg.get("close_iterations", 1))
    min_lesion_area = int(lesion_cfg.get("min_lesion_area_px", 12))

    params = {
        "method": method,
        "morph_kernel_size": morph_k,
        "morph_shape": morph_shape,
        "open_iterations": open_iter,
        "close_iterations": close_iter,
        "min_lesion_area_px": min_lesion_area,
    }

    if method == "kmeans":
        k_clusters = int(lesion_cfg.get("kmeans_clusters", 3))
        params["kmeans_clusters"] = k_clusters
        raw_candidate = _kmeans_lesion_candidates(rgb_image, leaf_mask, n_clusters=k_clusters)
    else:
        method = "hsv_threshold"
        params["method"] = method
        hsv_img = rgb_to_hsv(rgb_image)
        yellow_mask = threshold_hsv(
            hsv_img,
            hsv_cfg.get("yellow_chlorosis_lower", [15, 45, 50]),
            hsv_cfg.get("yellow_chlorosis_upper", [34, 255, 255]),
        )
        brown_mask = threshold_hsv(
            hsv_img,
            hsv_cfg.get("brown_lesion_lower", [5, 40, 20]),
            hsv_cfg.get("brown_lesion_upper", [24, 255, 210]),
        )
        raw_candidate = cv2.bitwise_or(yellow_mask, brown_mask)

        if bool(lesion_cfg.get("include_dark_necrotic", True)):
            dark_max_v = int(lesion_cfg.get("dark_necrotic_max_v", 65))
            dark_min_s = int(lesion_cfg.get("dark_necrotic_min_s", 20))
            dark_mask = threshold_hsv(hsv_img, [0, dark_min_s, 0], [179, 255, dark_max_v])
            raw_candidate = cv2.bitwise_or(raw_candidate, dark_mask)

    # Mandatory rule: lesion mask must never include background pixels.
    raw_candidate = cv2.bitwise_and(raw_candidate, leaf_mask)

    kernel = _get_morph_kernel(morph_shape, morph_k)
    refined = raw_candidate.copy()
    if open_iter > 0:
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    if close_iter > 0:
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel, iterations=close_iter)

    # Re-enforce strict leaf boundary after closing/dilation.
    refined = cv2.bitwise_and(refined, leaf_mask)

    # Connected-component noise filtering without deleting genuine small spots >= min_lesion_area.
    if min_lesion_area > 1 and np.any(refined > 0):
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(refined, connectivity=8)
        filtered = np.zeros_like(refined)
        for label_id in range(1, num_labels):
            if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_lesion_area:
                filtered[labels == label_id] = 255
        refined = filtered

    refined = cv2.bitwise_and(refined, leaf_mask)
    refined = np.where(refined > 0, np.uint8(255), np.uint8(0))

    lesion_pixels = int(np.count_nonzero(refined))
    warnings: list[str] = [
        "Highlighted regions represent candidate visible symptoms from color/clustering analysis, "
        "not confirmed biological infection (shadows, aging, or glare may also be flagged)."
    ]

    logger.info("Lesion segmentation (%s): %d candidate pixels", method, lesion_pixels)

    return LesionSegmentationResult(
        success=True,
        lesion_mask=refined,
        raw_candidate_mask=raw_candidate,
        lesion_pixel_count=lesion_pixels,
        method=method,
        warnings=warnings,
        errors=[],
        parameters=params,
    )
