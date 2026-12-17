"""End-to-end integration tests for `src/plantguard/pipeline.py`."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.plantguard.pipeline import run_analysis_pipeline
from src.plantguard.report_generator import generate_reports


def test_pipeline_end_to_end_without_trained_model(synthetic_leaf_bundle, save_image_file, tmp_path: Path):
    rgb, _, _ = synthetic_leaf_bundle
    img_path = save_image_file(rgb, "symptomatic_leaf.png")

    result = run_analysis_pipeline(img_path, model_path=tmp_path / "missing.keras")

    assert result["status"] == "success"
    assert result["leaf_segmentation"]["success"] is True
    assert result["lesion_segmentation"]["success"] is True
    assert result["severity"]["available"] is True
    assert result["severity"]["affected_area_percent"] > 0.0
    assert result["classification"]["available"] is False
    assert result["classification"]["predicted_class"] is None
    assert "final_overlay" in result["visualizations"]
    assert "final_annotated_result" in result["visualizations"]

    reports = generate_reports(result, output_dir=tmp_path)
    assert Path(reports["primary_report_path"]).exists()


def test_pipeline_stops_severity_on_segmentation_failure(save_image_file, tmp_path: Path):
    blank = np.full((256, 256, 3), 245, dtype=np.uint8)
    blank_path = save_image_file(blank, "blank.png")

    result = run_analysis_pipeline(blank_path, model_path=tmp_path / "missing.keras")

    assert result["status"] == "segmentation_failed"
    assert result["leaf_segmentation"]["success"] is False
    assert result["lesion_segmentation"]["success"] is False
    assert result["severity"]["available"] is False
    assert result["severity"]["affected_area_percent"] is None
    assert result["severity"]["severity_band"] == "Unavailable"


def test_pipeline_handles_invalid_upload_gracefully(tmp_path: Path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"corrupt")

    result = run_analysis_pipeline(bad)
    assert result["status"] == "validation_error"
    assert result["severity"]["available"] is False
    assert "error" in result
