"""Unit tests for PDF and JSON report generation (`src/plantguard/report_generator.py`)."""

from __future__ import annotations

import json
from pathlib import Path

from src.plantguard.pipeline import run_analysis_pipeline
from src.plantguard.report_generator import build_json_report_payload, generate_reports


def test_generate_reports_pdf_json_and_unique_names(synthetic_leaf_bundle, save_image_file, tmp_path: Path):
    rgb, _, _ = synthetic_leaf_bundle
    img_path = save_image_file(rgb, "test_leaf.png")
    result = run_analysis_pipeline(
        img_path,
        model_path=tmp_path / "nonexistent_model.keras",
    )

    rep1 = generate_reports(result, output_dir=tmp_path)
    rep2 = generate_reports(result, output_dir=tmp_path)

    p1 = Path(rep1["primary_report_path"])
    p2 = Path(rep2["primary_report_path"])
    j1 = Path(rep1["json_report_path"])

    assert p1.exists() and p1.stat().st_size > 500
    assert p2.exists() and p1 != p2
    assert j1.exists()

    data = json.loads(j1.read_text(encoding="utf-8"))
    assert data["project_name"] == "PlantGuard"
    assert data["classification"]["available"] is False
    assert data["severity"]["available"] is True
    assert "disclaimer" in data


def test_json_payload_handles_failed_segmentation(save_image_file, tmp_path: Path):
    import numpy as np

    blank = np.full((128, 128, 3), 230, dtype=np.uint8)
    blank_path = save_image_file(blank, "blank.png")
    result = run_analysis_pipeline(blank_path, model_path=tmp_path / "missing.keras")

    payload = build_json_report_payload(result)
    assert payload["status"] == "segmentation_failed"
    assert payload["severity"]["available"] is False
    assert payload["severity"]["severity_band"] == "Unavailable"
