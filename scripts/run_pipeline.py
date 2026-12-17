"""Command-line runner for the PlantGuard end-to-end analysis pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plantguard.logging_config import setup_logging
from src.plantguard.pipeline import run_analysis_pipeline
from src.plantguard.report_generator import generate_reports


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PlantGuard leaf analysis from CLI.")
    parser.add_argument("image_path", help="Path to input leaf image.")
    parser.add_argument("--report", action="store_true", help="Generate PDF and JSON reports in outputs/reports.")
    parser.add_argument("--model-path", default=None, help="Optional override path to trained Keras model.")
    args = parser.parse_args()

    setup_logging()
    result = run_analysis_pipeline(args.image_path, model_path=args.model_path)

    summary = {
        "status": result.get("status"),
        "image": result.get("image_metadata", {}).get("filename"),
        "leaf_segmentation_success": result.get("leaf_segmentation", {}).get("success"),
        "leaf_pixels": result.get("leaf_segmentation", {}).get("leaf_pixel_count"),
        "lesion_pixels": result.get("lesion_segmentation", {}).get("lesion_pixel_count"),
        "severity": result.get("severity"),
        "classification": result.get("classification"),
        "timings_ms": result.get("timings"),
        "warnings": result.get("warnings"),
    }
    print(json.dumps(summary, indent=2))

    if args.report and result.get("status") != "validation_error":
        rep_paths = generate_reports(result)
        print("Generated reports:", json.dumps(rep_paths, indent=2))

    return 0 if result.get("status") != "validation_error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
