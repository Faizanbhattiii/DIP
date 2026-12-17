"""End-to-end analysis pipeline coordinating all PlantGuard processing stages."""

from __future__ import annotations

import datetime
import logging
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable

from config.settings import load_config
from src.plantguard.classification import ClassificationResult, classify_leaf
from src.plantguard.color_analysis import analyze_hsv_colors
from src.plantguard.image_io import LoadedImage, load_image
from src.plantguard.leaf_segmentation import LeafSegmentationResult, segment_leaf
from src.plantguard.lesion_segmentation import LesionSegmentationResult, segment_lesions
from src.plantguard.preprocessing import preprocess_image
from src.plantguard.severity import SeverityResult, calculate_severity
from src.plantguard.validation import PlantGuardValidationError
from src.plantguard.visualization import build_stage_visualizations

logger = logging.getLogger("plantguard.pipeline")


def _dedupe_messages(messages: list[str]) -> list[str]:
    """Preserve message order while removing exact duplicates."""
    seen: set[str] = set()
    unique: list[str] = []
    for msg in messages:
        if msg and msg not in seen:
            seen.add(msg)
            unique.append(msg)
    return unique


def run_analysis_pipeline(
    source: str | Path | bytes | BinaryIO,
    filename: str | None = None,
    config: dict[str, Any] | None = None,
    preprocessing_overrides: dict[str, Any] | None = None,
    hsv_overrides: dict[str, Any] | None = None,
    leaf_seg_overrides: dict[str, Any] | None = None,
    lesion_seg_overrides: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    model_loader: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    """Execute the complete PlantGuard analysis workflow on an uploaded or local image.

    Returns a consistent structured dictionary for both success and controlled failure cases.
    """
    cfg = config or load_config()
    timestamp = datetime.datetime.now().isoformat(timespec="seconds")
    timings: dict[str, float] = {}
    warnings: list[str] = []

    total_start = time.perf_counter()

    # Stage 1: Load and validate image
    t0 = time.perf_counter()
    try:
        loaded: LoadedImage = load_image(source, filename=filename, config=cfg)
    except PlantGuardValidationError as exc:
        timings["image_loading_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)
        return {
            "status": "validation_error",
            "timestamp": timestamp,
            "error": str(exc),
            "image_metadata": {"filename": filename or (Path(source).name if isinstance(source, (str, Path)) else "unknown")},
            "preprocessing": {},
            "color_analysis": {},
            "leaf_segmentation": {"success": False, "errors": [str(exc)]},
            "classification": ClassificationResult(available=False, predicted_class=None, confidence=None, errors=["Skipped due to invalid input image."]).to_dict(),
            "lesion_segmentation": {"success": False, "errors": ["Skipped due to invalid input image."]},
            "severity": SeverityResult(available=False, leaf_pixels=None, affected_pixels=None, affected_area_percent=None, severity_band="Unavailable", errors=["Skipped due to invalid input image."]).to_dict(),
            "visualizations": {},
            "warnings": [str(exc)],
            "timings": timings,
        }
    timings["image_loading_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    warnings.extend(loaded.warnings)

    # Stage 2: Digital Image Preprocessing
    t0 = time.perf_counter()
    prep = preprocess_image(loaded.rgb_image, config=cfg, overrides=preprocessing_overrides)
    timings["preprocessing_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Stage 3: Disease Classification (independent of leaf mask; handles missing model gracefully)
    t0 = time.perf_counter()
    cls_res = classify_leaf(
        loaded.rgb_image,
        config=cfg,
        model_path=model_path,
        metadata_path=metadata_path,
        model_loader=model_loader,
    )
    timings["classification_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    warnings.extend(cls_res.warnings)

    # Stage 4: Leaf Segmentation
    t0 = time.perf_counter()
    leaf_res: LeafSegmentationResult = segment_leaf(
        prep.selected_image,
        valid_content_mask=prep.valid_content_mask,
        config=cfg,
        overrides=leaf_seg_overrides,
    )
    timings["leaf_segmentation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    warnings.extend(leaf_res.warnings)
    warnings.extend(leaf_res.errors)

    # Stage 5: HSV Color Analysis (restricted to leaf mask when available)
    t0 = time.perf_counter()
    color_res = analyze_hsv_colors(
        prep.selected_image,
        region_mask=leaf_res.leaf_mask if leaf_res.success else prep.valid_content_mask,
        config=cfg,
        hsv_overrides=hsv_overrides,
    )
    timings["color_analysis_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    # Stage 6 & 7: Lesion Segmentation & Severity Estimation (stopped if leaf mask failed)
    precision = int(cfg.get("classification", {}).get("confidence_display_precision", 2))
    if leaf_res.success:
        t0 = time.perf_counter()
        lesion_res: LesionSegmentationResult = segment_lesions(
            prep.selected_image,
            leaf_mask=leaf_res.leaf_mask,
            config=cfg,
            overrides=lesion_seg_overrides,
        )
        timings["lesion_segmentation_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        warnings.extend(lesion_res.warnings)
        warnings.extend(lesion_res.errors)

        t0 = time.perf_counter()
        if lesion_res.success and lesion_res.lesion_mask is not None:
            severity_res: SeverityResult = calculate_severity(
                leaf_mask=leaf_res.leaf_mask,
                lesion_mask=lesion_res.lesion_mask,
                precision=precision,
            )
        else:
            severity_res = SeverityResult(
                available=False,
                leaf_pixels=leaf_res.leaf_pixel_count,
                affected_pixels=None,
                affected_area_percent=None,
                severity_band="Unavailable",
                errors=lesion_res.errors or ["Lesion segmentation failed."],
                warnings=["Severity estimation stopped because lesion segmentation did not succeed."],
            )
        timings["severity_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        warnings.extend(severity_res.warnings)
        warnings.extend(severity_res.errors)
    else:
        timings["lesion_segmentation_ms"] = 0.0
        timings["severity_ms"] = 0.0
        lesion_res = LesionSegmentationResult(
            success=False,
            lesion_mask=None,
            raw_candidate_mask=None,
            lesion_pixel_count=0,
            method="skipped",
            errors=["Lesion segmentation skipped because leaf segmentation failed."],
        )
        severity_res = SeverityResult(
            available=False,
            leaf_pixels=None,
            affected_pixels=None,
            affected_area_percent=None,
            severity_band="Unavailable",
            errors=["Severity estimation stopped because leaf segmentation failed."],
            warnings=["Cannot estimate affected area without a valid leaf mask."],
        )
        warnings.extend(severity_res.warnings)

    # Stage 8: Visualizations
    t0 = time.perf_counter()
    cls_dict = cls_res.to_dict()
    sev_dict = severity_res.to_dict()
    visualizations = build_stage_visualizations(
        preprocessing_result=prep,
        color_result=color_res,
        leaf_result=leaf_res,
        lesion_result=lesion_res,
        classification_info=cls_dict,
        severity_info=sev_dict,
        config=cfg,
    )
    timings["visualization_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    timings["total_ms"] = round((time.perf_counter() - total_start) * 1000.0, 2)

    status = "success" if leaf_res.success else "segmentation_failed"

    return {
        "status": status,
        "timestamp": timestamp,
        "image_metadata": loaded.to_metadata_dict(),
        "preprocessing": {
            "selected_method": prep.selected_method,
            "metadata": prep.metadata,
        },
        "color_analysis": {
            "channel_stats": color_res.channel_stats,
            "tissue_proportions_percent": color_res.tissue_proportions_percent,
            "thresholds_used": color_res.thresholds_used,
        },
        "leaf_segmentation": {
            "success": leaf_res.success,
            "method": leaf_res.method,
            "leaf_pixel_count": leaf_res.leaf_pixel_count,
            "bounding_box": leaf_res.bounding_box,
            "area_ratio": leaf_res.area_ratio,
            "parameters": leaf_res.parameters,
            "warnings": leaf_res.warnings,
            "errors": leaf_res.errors,
        },
        "classification": cls_dict,
        "lesion_segmentation": {
            "success": lesion_res.success,
            "method": lesion_res.method,
            "lesion_pixel_count": lesion_res.lesion_pixel_count,
            "parameters": lesion_res.parameters,
            "warnings": lesion_res.warnings,
            "errors": lesion_res.errors,
        },
        "severity": sev_dict,
        "visualizations": visualizations,
        "warnings": _dedupe_messages(warnings),
        "timings": timings,
    }
