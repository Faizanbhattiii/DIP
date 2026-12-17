"""Evaluation metrics for classification, segmentation, severity, enhancement, and runtime."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plantguard.severity import calculate_severity
from src.plantguard.validation import validate_binary_mask


def evaluate_classification(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    output_dir: str | Path | None = None,
    prefix: str = "classifier",
) -> dict[str, Any]:
    """Compute multiclass classification metrics (macro & weighted) and save artifacts if requested."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)

    if y_true_arr.shape != y_pred_arr.shape or y_true_arr.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical shape.")
    if not class_names:
        raise ValueError("class_names must be a non-empty sequence.")

    labels = list(range(len(class_names)))
    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    per_p, per_r, per_f1, per_support = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)

    per_class_rows = [
        {
            "class_name": str(class_names[i]),
            "precision": round(float(per_p[i]), 4),
            "recall": round(float(per_r[i]), 4),
            "f1_score": round(float(per_f1[i]), 4),
            "support": int(per_support[i]),
        }
        for i in labels
    ]

    report_text = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=[str(c) for c in class_names],
        zero_division=0,
    )

    summary = {
        "num_samples": int(y_true_arr.size),
        "accuracy": round(acc, 4),
        "averaging_methods": ["macro", "weighted"],
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_precision": round(float(weighted_p), 4),
        "weighted_recall": round(float(weighted_r), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class_metrics": per_class_rows,
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_text,
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(per_class_rows).to_csv(out_path / f"{prefix}_per_class_metrics.csv", index=False)
        (out_path / f"{prefix}_classification_report.txt").write_text(report_text, encoding="utf-8")
        with (out_path / f"{prefix}_metrics_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        plot_confusion_matrix(cm, class_names, out_path / f"{prefix}_confusion_matrix.png", title=f"{prefix} Confusion Matrix")

    return summary


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Save a labeled confusion-matrix heatmap PNG."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 0.9), max(5, len(class_names) * 0.8)), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_file)
    plt.close(fig)
    return out_file


def compute_iou_dice(
    predicted_mask: np.ndarray,
    reference_mask: np.ndarray,
    empty_convention: str = "one_if_both_empty",
) -> dict[str, Any]:
    """Compute IoU and Dice similarity between two binary masks.

    Empty-mask convention ('one_if_both_empty'):
        - If both predicted and reference masks are empty (|A| == 0 and |B| == 0),
          IoU = 1.0 and Dice = 1.0 (agreement on absence of target region).
        - If exactly one mask is empty, IoU = 0.0 and Dice = 0.0.
    """
    pred_check = validate_binary_mask(predicted_mask, name="predicted_mask", allow_empty=True)
    ref_check = validate_binary_mask(reference_mask, expected_shape=predicted_mask.shape if isinstance(predicted_mask, np.ndarray) and predicted_mask.ndim == 2 else None, name="reference_mask", allow_empty=True)
    if not pred_check.is_valid or not ref_check.is_valid:
        raise ValueError(" ".join(pred_check.errors + ref_check.errors))

    pred_bool = predicted_mask > 0
    ref_bool = reference_mask > 0

    pred_sum = int(np.count_nonzero(pred_bool))
    ref_sum = int(np.count_nonzero(ref_bool))
    intersection = int(np.count_nonzero(pred_bool & ref_bool))
    union = int(np.count_nonzero(pred_bool | ref_bool))

    if pred_sum == 0 and ref_sum == 0:
        iou = 1.0 if empty_convention == "one_if_both_empty" else 0.0
        dice = 1.0 if empty_convention == "one_if_both_empty" else 0.0
    elif union == 0:
        iou, dice = 0.0, 0.0
    else:
        iou = float(intersection) / float(union)
        dice = (2.0 * float(intersection)) / float(pred_sum + ref_sum)

    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "intersection_pixels": intersection,
        "union_pixels": union,
        "predicted_pixels": pred_sum,
        "reference_pixels": ref_sum,
        "empty_convention": empty_convention,
    }


def evaluate_segmentation_dataset(
    leaf_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    lesion_pairs: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Evaluate leaf-mask and lesion-mask IoU/Dice separately (never merged into one score)."""
    result: dict[str, Any] = {}

    if leaf_pairs:
        leaf_scores = [compute_iou_dice(pred, ref) for pred, ref in leaf_pairs]
        result["leaf_segmentation"] = {
            "count": len(leaf_scores),
            "mean_iou": round(float(np.mean([s["iou"] for s in leaf_scores])), 4),
            "mean_dice": round(float(np.mean([s["dice"] for s in leaf_scores])), 4),
            "per_image": leaf_scores,
        }

    if lesion_pairs:
        lesion_scores = [compute_iou_dice(pred, ref) for pred, ref in lesion_pairs]
        result["lesion_segmentation"] = {
            "count": len(lesion_scores),
            "mean_iou": round(float(np.mean([s["iou"] for s in lesion_scores])), 4),
            "mean_dice": round(float(np.mean([s["dice"] for s in lesion_scores])), 4),
            "per_image": lesion_scores,
        }

    return result


def evaluate_severity_mae(
    reference_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
    predicted_pairs: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Compute severity estimation MAE in percentage points across annotated mask pairs.

    Each entry in `reference_pairs` and `predicted_pairs` is `(leaf_mask, lesion_mask)`.
    """
    if len(reference_pairs) != len(predicted_pairs) or len(reference_pairs) == 0:
        raise ValueError("reference_pairs and predicted_pairs must have the same non-zero length.")

    records: list[dict[str, Any]] = []
    abs_errors: list[float] = []

    for idx, ((ref_leaf, ref_lesion), (pred_leaf, pred_lesion)) in enumerate(
        zip(reference_pairs, predicted_pairs)
    ):
        ref_sev = calculate_severity(ref_leaf, ref_lesion, precision=4)
        pred_sev = calculate_severity(pred_leaf, pred_lesion, precision=4)

        if not ref_sev.available or ref_sev.affected_area_percent is None:
            raise ValueError(f"Invalid reference masks at index {idx}: {ref_sev.errors}")
        if not pred_sev.available or pred_sev.affected_area_percent is None:
            raise ValueError(f"Invalid predicted masks at index {idx}: {pred_sev.errors}")

        err = abs(float(pred_sev.affected_area_percent) - float(ref_sev.affected_area_percent))
        abs_errors.append(err)
        records.append(
            {
                "index": idx,
                "reference_percent": ref_sev.affected_area_percent,
                "predicted_percent": pred_sev.affected_area_percent,
                "absolute_error_pp": round(err, 4),
            }
        )

    mae = float(np.mean(abs_errors))
    return {
        "count": len(records),
        "mae_percentage_points": round(mae, 4),
        "per_image": records,
    }


def evaluate_enhancement_psnr_ssim(
    reference_rgb: np.ndarray,
    enhanced_rgb: np.ndarray,
) -> dict[str, Any]:
    """Compute PSNR (dB) and luminance SSIM when a suitable reference image exists."""
    if reference_rgb.shape != enhanced_rgb.shape:
        raise ValueError(f"Image shapes must match, got {reference_rgb.shape} vs {enhanced_rgb.shape}.")

    ref_f = reference_rgb.astype(np.float64)
    enh_f = enhanced_rgb.astype(np.float64)
    mse = float(np.mean((ref_f - enh_f) ** 2))
    if mse == 0.0:
        psnr = float("inf")
    else:
        psnr = float(10.0 * np.log10((255.0**2) / mse))

    # Compute SSIM on grayscale luminance channel (Wang et al., 2004).
    ref_y = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)
    enh_y = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2GRAY).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu1 = cv2.GaussianBlur(ref_y, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(enh_y, (11, 11), 1.5)
    sigma1_sq = cv2.GaussianBlur(ref_y * ref_y, (11, 11), 1.5) - mu1 * mu1
    sigma2_sq = cv2.GaussianBlur(enh_y * enh_y, (11, 11), 1.5) - mu2 * mu2
    sigma12 = cv2.GaussianBlur(ref_y * enh_y, (11, 11), 1.5) - mu1 * mu2

    num = (2.0 * mu1 * mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1 * mu1 + mu2 * mu2 + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    ssim = float(np.mean(ssim_map))

    return {
        "psnr_db": round(psnr, 4) if np.isfinite(psnr) else "inf",
        "ssim": round(ssim, 4),
        "note": "Higher PSNR/SSIM measures signal fidelity to reference, not biological diagnostic quality.",
    }


def benchmark_runtime(
    fn: Callable[[Any], Any],
    items: Sequence[Any],
    image_dimensions: str = "256x256",
    device_label: str = "CPU",
    includes_model_loading: bool = False,
) -> dict[str, Any]:
    """Measure average and median per-image processing time in milliseconds."""
    if not items:
        raise ValueError("items must not be empty for runtime benchmarking.")

    durations_ms: list[float] = []
    for item in items:
        t0 = time.perf_counter()
        fn(item)
        durations_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "num_images": len(items),
        "image_dimensions": image_dimensions,
        "device": device_label,
        "includes_model_loading": includes_model_loading,
        "mean_ms": round(float(np.mean(durations_ms)), 2),
        "median_ms": round(float(np.median(durations_ms)), 2),
        "min_ms": round(float(np.min(durations_ms)), 2),
        "max_ms": round(float(np.max(durations_ms)), 2),
    }
