"""Leaf extraction and mask validation module for PlantGuard."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from config.settings import load_config
from src.plantguard.color_analysis import rgb_to_hsv, threshold_hsv
from src.plantguard.validation import validate_binary_mask

logger = logging.getLogger("plantguard.leaf_segmentation")


@dataclass
class LeafSegmentationResult:
    """Outputs of leaf segmentation and contour validation."""

    success: bool
    leaf_mask: np.ndarray
    extracted_leaf: np.ndarray
    contour_image: np.ndarray
    leaf_pixel_count: int
    bounding_box: tuple[int, int, int, int] | None
    area_ratio: float
    method: str
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)


def _get_morph_kernel(shape_name: str, kernel_size: int) -> np.ndarray:
    """Create an OpenCV morphological structuring element."""
    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    shape_map = {
        "ellipse": cv2.MORPH_ELLIPSE,
        "rect": cv2.MORPH_RECT,
        "cross": cv2.MORPH_CROSS,
    }
    shape = shape_map.get(shape_name.lower(), cv2.MORPH_ELLIPSE)
    return cv2.getStructuringElement(shape, (k, k))


def _otsu_foreground_mask(rgb_image: np.ndarray, valid_content_mask: np.ndarray | None = None) -> np.ndarray:
    """Estimate foreground mask via Otsu thresholding on Saturation + LAB green-red contrast."""
    hsv = rgb_to_hsv(rgb_image)
    sat = hsv[:, :, 1]

    # Combine saturation with LAB 'a' channel distance from neutral gray (128) so green/brown leaves stand out.
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    a_dist = np.abs(lab[:, :, 1].astype(np.int16) - 128).astype(np.uint8)
    score = cv2.max(sat, cv2.multiply(a_dist, 2))

    if valid_content_mask is not None and np.any(valid_content_mask > 0):
        valid_pixels = score[valid_content_mask > 0]
        if valid_pixels.size == 0 or np.std(valid_pixels) < 1.0:
            return np.zeros(rgb_image.shape[:2], dtype=np.uint8)
        thresh_val, _ = cv2.threshold(valid_pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = np.where(score >= thresh_val, np.uint8(255), np.uint8(0))
        mask = cv2.bitwise_and(mask, valid_content_mask)
    else:
        _, mask = cv2.threshold(score, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Check border pixels; if most border pixels are marked foreground, invert polarity.
    border_pixels = np.concatenate([mask[0, :], mask[-1, :], mask[:, 0], mask[:, -1]])
    if np.mean(border_pixels == 255) > 0.65:
        mask = cv2.bitwise_not(mask)
        if valid_content_mask is not None:
            mask = cv2.bitwise_and(mask, valid_content_mask)

    return np.where(mask > 0, np.uint8(255), np.uint8(0))


def _kmeans_leaf_mask(
    rgb_image: np.ndarray,
    k: int = 2,
    valid_content_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Experimental K-means clustering leaf mask in LAB color space."""
    lab = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2LAB)
    hsv = rgb_to_hsv(rgb_image)
    h, w = rgb_image.shape[:2]

    if valid_content_mask is not None:
        valid_bool = valid_content_mask > 0
    else:
        valid_bool = np.ones((h, w), dtype=bool)

    pixels = lab[valid_bool].astype(np.float32)
    if pixels.shape[0] < max(10, k):
        return np.zeros((h, w), dtype=np.uint8)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels_flat = labels.flatten()

    # Select cluster with highest plant-color/saturation score and lowest border dominance.
    sat_valid = hsv[:, :, 1][valid_bool].astype(np.float32)
    a_valid = lab[:, :, 1][valid_bool].astype(np.float32)

    best_cluster = 0
    best_score = -1e9
    for cid in range(k):
        cluster_idx = labels_flat == cid
        if not np.any(cluster_idx):
            continue
        mean_sat = float(np.mean(sat_valid[cluster_idx]))
        # Green leaves have lower LAB 'a' (< 128), brown/yellow have higher saturation.
        green_bias = float(max(0.0, 128.0 - np.mean(a_valid[cluster_idx])))
        score = mean_sat + green_bias
        if score > best_score:
            best_score = score
            best_cluster = cid

    mask = np.zeros((h, w), dtype=np.uint8)
    mask_valid = np.where(labels_flat == best_cluster, np.uint8(255), np.uint8(0))
    mask[valid_bool] = mask_valid
    return mask


def _fill_internal_holes(mask: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside the leaf mask (e.g., bright lesions surrounded by leaf tissue)."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return mask
    filled = mask.copy()
    for idx, hier in enumerate(hierarchy[0]):
        # Child contours (hier[3] != -1) represent holes inside outer components.
        if hier[3] != -1:
            cv2.drawContours(filled, contours, idx, 255, thickness=cv2.FILLED)
    return filled


def segment_leaf(
    rgb_image: np.ndarray,
    valid_content_mask: np.ndarray | None = None,
    config: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> LeafSegmentationResult:
    """Isolate the primary plant leaf from background using configurable DIP methods."""
    if not isinstance(rgb_image, np.ndarray) or rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("segment_leaf requires a 3-channel RGB uint8 image.")

    cfg = config or load_config()
    hsv_cfg = cfg.get("hsv", {})
    seg_cfg = {**cfg.get("leaf_segmentation", {}), **(overrides or {})}
    uniform_thresh = float(cfg.get("image", {}).get("uniform_std_threshold", 3.0))

    h, w = rgb_image.shape[:2]
    if valid_content_mask is None:
        content_mask = np.full((h, w), 255, dtype=np.uint8)
    else:
        content_mask = np.where(valid_content_mask > 0, np.uint8(255), np.uint8(0))

    valid_pixel_total = int(np.count_nonzero(content_mask))
    empty_mask = np.zeros((h, w), dtype=np.uint8)
    contour_color = tuple(int(c) for c in cfg.get("reporting", {}).get("contour_color_rgb", [34, 197, 94]))

    method = str(seg_cfg.get("method", "combined_hsv_otsu")).lower()
    params = {
        "method": method,
        "morph_kernel_size": int(seg_cfg.get("morph_kernel_size", 5)),
        "morph_shape": str(seg_cfg.get("morph_shape", "ellipse")),
        "open_iterations": int(seg_cfg.get("open_iterations", 1)),
        "close_iterations": int(seg_cfg.get("close_iterations", 2)),
    }

    # Check if valid content area is blank/uniform before attempting segmentation.
    if valid_pixel_total == 0:
        return LeafSegmentationResult(
            success=False,
            leaf_mask=empty_mask,
            extracted_leaf=np.zeros_like(rgb_image),
            contour_image=rgb_image.copy(),
            leaf_pixel_count=0,
            bounding_box=None,
            area_ratio=0.0,
            method=method,
            errors=["Valid image region is empty; leaf segmentation cannot proceed."],
            parameters=params,
        )

    valid_std = float(np.std(rgb_image[content_mask > 0].astype(np.float32)))
    if valid_std < uniform_thresh:
        return LeafSegmentationResult(
            success=False,
            leaf_mask=empty_mask,
            extracted_leaf=np.zeros_like(rgb_image),
            contour_image=rgb_image.copy(),
            leaf_pixel_count=0,
            bounding_box=None,
            area_ratio=0.0,
            method=method,
            errors=[
                f"Input image is blank or uniform (std={valid_std:.2f}); no leaf foreground could be separated."
            ],
            parameters=params,
        )

    hsv_img = rgb_to_hsv(rgb_image)
    tissue_lower = hsv_cfg.get("leaf_tissue_lower", [10, 25, 20])
    tissue_upper = hsv_cfg.get("leaf_tissue_upper", [95, 255, 255])

    if method == "hsv_only":
        raw_mask = threshold_hsv(hsv_img, tissue_lower, tissue_upper)
    elif method == "otsu":
        raw_mask = _otsu_foreground_mask(rgb_image, content_mask)
    elif method == "kmeans":
        k_val = int(seg_cfg.get("kmeans_k", 2))
        raw_mask = _kmeans_leaf_mask(rgb_image, k=k_val, valid_content_mask=content_mask)
    else:
        method = "combined_hsv_otsu"
        hsv_tissue = threshold_hsv(hsv_img, tissue_lower, tissue_upper)
        otsu_mask = _otsu_foreground_mask(rgb_image, content_mask)
        # Union captures both green/chlorotic HSV leaf tissue and high-saturation diseased regions.
        raw_mask = cv2.bitwise_or(hsv_tissue, otsu_mask)

    raw_mask = cv2.bitwise_and(raw_mask, content_mask)

    # Morphological refinement
    kernel = _get_morph_kernel(params["morph_shape"], params["morph_kernel_size"])
    refined = raw_mask.copy()
    if params["open_iterations"] > 0:
        refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel, iterations=params["open_iterations"])
    if params["close_iterations"] > 0:
        refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel, iterations=params["close_iterations"])

    refined = _fill_internal_holes(refined)
    refined = cv2.bitwise_and(refined, content_mask)

    # Contour analysis
    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_contour_area = max(25.0, float(seg_cfg.get("min_contour_area_ratio", 0.01)) * valid_pixel_total)
    significant_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]

    warnings: list[str] = []
    errors: list[str] = []

    if not significant_contours:
        return LeafSegmentationResult(
            success=False,
            leaf_mask=empty_mask,
            extracted_leaf=np.zeros_like(rgb_image),
            contour_image=rgb_image.copy(),
            leaf_pixel_count=0,
            bounding_box=None,
            area_ratio=0.0,
            method=method,
            warnings=warnings,
            errors=["No plausible leaf contour was detected in the image."],
            parameters=params,
        )

    significant_contours.sort(key=cv2.contourArea, reverse=True)
    primary_contour = significant_contours[0]
    primary_area = float(cv2.contourArea(primary_contour))

    multi_thresh = float(seg_cfg.get("multi_component_ratio_threshold", 0.25))
    if len(significant_contours) > 1:
        second_area = float(cv2.contourArea(significant_contours[1]))
        if second_area >= multi_thresh * primary_area and bool(seg_cfg.get("single_leaf_mode", True)):
            warnings.append(
                f"Detected {len(significant_contours)} significant leaf-like regions. "
                "Single-leaf input is recommended; using the primary region only."
            )

    final_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(final_mask, [primary_contour], contourIdx=-1, color=255, thickness=cv2.FILLED)
    final_mask = cv2.bitwise_and(final_mask, refined)
    final_mask = cv2.bitwise_and(final_mask, content_mask)
    final_mask = np.where(final_mask > 0, np.uint8(255), np.uint8(0))

    leaf_pixel_count = int(np.count_nonzero(final_mask))
    area_ratio = float(leaf_pixel_count) / float(valid_pixel_total)

    min_area_warn = float(seg_cfg.get("min_area_ratio_warning", 0.02))
    max_area_warn = float(seg_cfg.get("max_area_ratio_warning", 0.95))

    mask_check = validate_binary_mask(final_mask, expected_shape=(h, w), name="leaf_mask", allow_empty=False)
    if not mask_check.is_valid:
        errors.extend(mask_check.errors)

    if area_ratio < min_area_warn:
        errors.append(
            f"Segmented leaf area is implausibly small ({area_ratio * 100:.2f}% of image); "
            "leaf extraction likely failed."
        )
    elif area_ratio > max_area_warn:
        errors.append(
            f"Segmented leaf mask covers {area_ratio * 100:.2f}% of the image; "
            "background separation likely failed."
        )

    bbox = cv2.boundingRect(primary_contour)
    extracted_leaf = cv2.bitwise_and(rgb_image, rgb_image, mask=final_mask)

    contour_vis = rgb_image.copy()
    cv2.drawContours(contour_vis, [primary_contour], -1, contour_color, thickness=2)
    x, y, bw, bh = bbox
    cv2.rectangle(contour_vis, (x, y), (x + bw, y + bh), (250, 204, 21), 1)

    success = len(errors) == 0
    if not success:
        logger.warning("Leaf segmentation failed validation: %s", "; ".join(errors))
    else:
        logger.info("Leaf segmented (%s): %d pixels (%.2f%%)", method, leaf_pixel_count, area_ratio * 100.0)

    return LeafSegmentationResult(
        success=success,
        leaf_mask=final_mask if success else empty_mask,
        extracted_leaf=extracted_leaf if success else np.zeros_like(rgb_image),
        contour_image=contour_vis,
        leaf_pixel_count=leaf_pixel_count if success else 0,
        bounding_box=bbox if success else None,
        area_ratio=round(area_ratio, 4),
        method=method,
        warnings=warnings,
        errors=errors,
        parameters=params,
    )
