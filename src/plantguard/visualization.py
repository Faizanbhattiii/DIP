"""Explainable intermediate and final visualizations for PlantGuard."""

from __future__ import annotations

from typing import Any

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def create_lesion_overlay(
    rgb_image: np.ndarray,
    leaf_mask: np.ndarray | None,
    lesion_mask: np.ndarray | None,
    overlay_color: tuple[int, int, int] = (220, 38, 38),
    contour_color: tuple[int, int, int] = (34, 197, 94),
    alpha: float = 0.45,
) -> np.ndarray:
    """Create an explainable RGB overlay highlighting candidate symptomatic regions and leaf boundary."""
    canvas = rgb_image.copy()

    if lesion_mask is not None and np.any(lesion_mask > 0):
        # Strictly highlight only pixels inside both leaf_mask and lesion_mask if leaf_mask is provided.
        if leaf_mask is not None:
            active = (lesion_mask > 0) & (leaf_mask > 0)
        else:
            active = lesion_mask > 0

        color_arr = np.array(overlay_color, dtype=np.float32)
        blended = (
            (1.0 - alpha) * canvas[active].astype(np.float32) + alpha * color_arr
        )
        canvas[active] = np.clip(blended, 0, 255).astype(np.uint8)

    if leaf_mask is not None and np.any(leaf_mask > 0):
        contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, contour_color, thickness=2)

    return canvas


def create_annotated_summary_image(
    overlay_image: np.ndarray,
    classification_info: dict[str, Any],
    severity_info: dict[str, Any],
) -> np.ndarray:
    """Render an annotated summary RGB image with a clean legend and numeric banner."""
    fig, ax = plt.subplots(figsize=(6.4, 5.8), dpi=130)
    ax.imshow(overlay_image)
    ax.axis("off")

    pred_cls = classification_info.get("predicted_class")
    conf = classification_info.get("confidence")
    if classification_info.get("available") and pred_cls is not None:
        cls_line = f"Prediction: {pred_cls} ({(conf or 0.0) * 100:.2f}%)"
    else:
        cls_line = "Prediction: Unavailable (no trained model)"

    if severity_info.get("available"):
        sev_line = (
            f"Candidate Affected Area: {severity_info.get('affected_area_percent'):.2f}% "
            f"[{severity_info.get('severity_band')} (Experimental)]"
        )
        px_line = (
            f"Leaf Pixels: {severity_info.get('leaf_pixels'):,} | "
            f"Candidate Symptomatic Pixels: {severity_info.get('affected_pixels'):,}"
        )
    else:
        sev_line = "Candidate Affected Area: Unavailable (segmentation failed)"
        px_line = "Leaf Pixels: N/A | Candidate Symptomatic Pixels: N/A"

    ax.set_title("PlantGuard — Final Annotated Result", fontsize=11, fontweight="bold", pad=10)
    caption = (
        f"{cls_line}\n{sev_line}\n{px_line}\n"
        "Red tint = candidate symptomatic pixels | Green outline = extracted leaf boundary\n"
        "Note: Visible symptom analysis only — not a confirmed diagnosis."
    )
    fig.text(
        0.5,
        0.02,
        caption,
        ha="center",
        va="bottom",
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    plt.tight_layout(rect=(0.0, 0.14, 1.0, 1.0))

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb


def build_stage_visualizations(
    preprocessing_result: Any,
    color_result: Any,
    leaf_result: Any,
    lesion_result: Any,
    classification_info: dict[str, Any],
    severity_info: dict[str, Any],
    config: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """Assemble the complete set of explainable visual outputs from pipeline stage results."""
    rep_cfg = (config or {}).get("reporting", {})
    overlay_color = tuple(int(c) for c in rep_cfg.get("overlay_color_rgb", [220, 38, 38]))
    contour_color = tuple(int(c) for c in rep_cfg.get("contour_color_rgb", [34, 197, 94]))
    alpha = float(rep_cfg.get("overlay_alpha", 0.45))

    working_rgb = preprocessing_result.resized_image
    leaf_mask = leaf_result.leaf_mask if leaf_result.success else None
    lesion_mask = lesion_result.lesion_mask if (lesion_result is not None and lesion_result.success) else None

    overlay = create_lesion_overlay(
        working_rgb,
        leaf_mask=leaf_mask,
        lesion_mask=lesion_mask,
        overlay_color=overlay_color,
        contour_color=contour_color,
        alpha=alpha,
    )
    annotated = create_annotated_summary_image(overlay, classification_info, severity_info)

    empty_mask = np.zeros(working_rgb.shape[:2], dtype=np.uint8)

    return {
        "original_image": preprocessing_result.original_image,
        "resized_image": preprocessing_result.resized_image,
        "gaussian_image": preprocessing_result.gaussian_image,
        "median_image": preprocessing_result.median_image,
        "selected_preprocessed_image": preprocessing_result.selected_image,
        "clahe_image": preprocessing_result.clahe_image,
        "hsv_visualization": color_result.hsv_visual_rgb,
        # Keep binary masks strictly 2D uint8 (0 and 255) so they are never converted to misleading colors.
        "leaf_binary_mask": leaf_result.leaf_mask,
        "background_removed_leaf": leaf_result.extracted_leaf,
        "leaf_contour_image": leaf_result.contour_image,
        "lesion_binary_mask": lesion_mask if lesion_mask is not None else empty_mask,
        "final_overlay": overlay,
        "final_annotated_result": annotated,
    }
