"""Unit tests for evaluation metrics (`src/plantguard/evaluation.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.plantguard.evaluation import (
    benchmark_runtime,
    compute_iou_dice,
    evaluate_classification,
    evaluate_enhancement_psnr_ssim,
    evaluate_segmentation_dataset,
    evaluate_severity_mae,
)


def test_evaluate_classification_metrics_and_artifacts(tmp_path: Path):
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 2]
    classes = ["A", "B", "C"]

    summary = evaluate_classification(y_true, y_pred, classes, output_dir=tmp_path, prefix="unit")
    assert summary["accuracy"] == pytest.approx(5 / 6, abs=1e-3)
    assert len(summary["confusion_matrix"]) == 3
    assert (tmp_path / "unit_per_class_metrics.csv").exists()
    assert (tmp_path / "unit_confusion_matrix.png").exists()
    assert (tmp_path / "unit_classification_report.txt").exists()


def test_compute_iou_dice_and_empty_convention():
    a = np.zeros((10, 10), dtype=np.uint8)
    b = np.zeros((10, 10), dtype=np.uint8)
    a[0:4, 0:4] = 255  # 16 px
    b[2:6, 2:6] = 255  # 16 px; overlap 2x2 = 4 px; union = 28 px

    scores = compute_iou_dice(a, b)
    assert scores["iou"] == pytest.approx(4 / 28, abs=1e-4)
    assert scores["dice"] == pytest.approx(8 / 32, abs=1e-4)

    empty = np.zeros((10, 10), dtype=np.uint8)
    both_empty = compute_iou_dice(empty, empty)
    assert both_empty["iou"] == 1.0
    assert both_empty["dice"] == 1.0

    one_empty = compute_iou_dice(a, empty)
    assert one_empty["iou"] == 0.0
    assert one_empty["dice"] == 0.0

    seg_eval = evaluate_segmentation_dataset(leaf_pairs=[(a, b)], lesion_pairs=[(empty, empty)])
    assert "leaf_segmentation" in seg_eval and "lesion_segmentation" in seg_eval


def test_severity_mae_and_enhancement_metrics():
    leaf = np.zeros((10, 10), dtype=np.uint8)
    leaf[:, :] = 255  # 100 px

    ref_lesion = np.zeros((10, 10), dtype=np.uint8)
    ref_lesion[:2, :] = 255  # 20%

    pred_lesion = np.zeros((10, 10), dtype=np.uint8)
    pred_lesion[:3, :] = 255  # 30%

    mae_res = evaluate_severity_mae([(leaf, ref_lesion)], [(leaf, pred_lesion)])
    assert mae_res["mae_percentage_points"] == pytest.approx(10.0, abs=1e-4)

    img = np.full((32, 32, 3), 120, dtype=np.uint8)
    enh = evaluate_enhancement_psnr_ssim(img, img)
    assert enh["psnr_db"] == "inf"
    assert enh["ssim"] == pytest.approx(1.0, abs=1e-4)

    rt = benchmark_runtime(lambda x: x, [1, 2, 3])
    assert rt["num_images"] == 3 and rt["mean_ms"] >= 0.0
