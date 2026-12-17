"""PDF, HTML fallback, and JSON report generator for PlantGuard."""

from __future__ import annotations

import datetime
import html
import json
import logging
import tempfile
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from config.settings import load_config, resolve_path

logger = logging.getLogger("plantguard.report_generator")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Path scalars into JSON-serializable native Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items() if not isinstance(v, np.ndarray)}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return f"<omitted ndarray shape={obj.shape}>"
    return obj


def build_json_report_payload(pipeline_result: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly serializable analysis data (excluding raw image arrays)."""
    img_meta = pipeline_result.get("image_metadata", {})
    cls = pipeline_result.get("classification", {})
    sev = pipeline_result.get("severity", {})
    leaf = pipeline_result.get("leaf_segmentation", {})
    lesion = pipeline_result.get("lesion_segmentation", {})
    prep = pipeline_result.get("preprocessing", {})

    payload = {
        "project_name": "PlantGuard",
        "generated_at": pipeline_result.get("timestamp") or datetime.datetime.now().isoformat(timespec="seconds"),
        "status": pipeline_result.get("status"),
        "image_metadata": _to_json_safe(img_meta),
        "preprocessing_metadata": _to_json_safe(prep.get("metadata", {})),
        "leaf_segmentation": {
            "success": leaf.get("success", False),
            "method": leaf.get("method"),
            "leaf_pixel_count": leaf.get("leaf_pixel_count"),
            "bounding_box": leaf.get("bounding_box"),
            "area_ratio": leaf.get("area_ratio"),
            "errors": leaf.get("errors", []),
            "warnings": leaf.get("warnings", []),
        },
        "lesion_segmentation": {
            "success": lesion.get("success", False),
            "method": lesion.get("method"),
            "lesion_pixel_count": lesion.get("lesion_pixel_count"),
            "errors": lesion.get("errors", []),
            "warnings": lesion.get("warnings", []),
        },
        "classification": _to_json_safe(cls),
        "severity": _to_json_safe(sev),
        "timings_ms": _to_json_safe(pipeline_result.get("timings", {})),
        "warnings": _to_json_safe(pipeline_result.get("warnings", [])),
        "disclaimer": (
            "PlantGuard analyzes visible leaf image symptoms only. Outputs are experimental, do not constitute "
            "a confirmed agricultural diagnosis, and do not recommend pesticide or chemical treatments."
        ),
    }
    return _to_json_safe(payload)


def _save_temp_png(arr: np.ndarray, tmp_dir: Path, name: str) -> Path:
    """Save a 2D grayscale or 3D RGB uint8 NumPy array cleanly to a temporary PNG."""
    out = tmp_dir / f"{name}.png"
    if arr.ndim == 2:
        Image.fromarray(arr, mode="L").save(out)
    else:
        Image.fromarray(arr, mode="RGB").save(out)
    return out


def _pdf_safe_text(text: str) -> str:
    """Sanitize characters outside Latin-1 for standard built-in FPDF fonts."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf_report(
    pipeline_result: dict[str, Any],
    output_path: Path,
) -> Path:
    """Generate a structured PDF report using fpdf2."""
    from fpdf import FPDF

    payload = build_json_report_payload(pipeline_result)
    vis = pipeline_result.get("visualizations", {})

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "PlantGuard - Leaf Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(
        0,
        6,
        _pdf_safe_text(f"Generated: {payload['generated_at']}  |  Status: {payload['status']}"),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    # Image metadata
    meta = payload.get("image_metadata", {})
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Input Image Details", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, _pdf_safe_text(f"Filename: {meta.get('filename', 'N/A')}"), new_x="LMARGIN", new_y="NEXT")
    pdf.cell(
        0,
        6,
        _pdf_safe_text(
            f"Original Dimensions: {meta.get('original_width', 'N/A')} x {meta.get('original_height', 'N/A')} px "
            f"(Mode: {meta.get('original_mode', 'N/A')})"
        ),
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(2)

    # Classification section
    cls = payload.get("classification", {})
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Disease Classification (Model Prediction)", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if cls.get("available"):
        conf_pct = float(cls.get("confidence") or 0.0) * 100.0
        pdf.cell(
            0,
            6,
            _pdf_safe_text(f"Predicted Class: {cls.get('predicted_class')}  |  Confidence: {conf_pct:.2f}%"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.cell(
            0,
            6,
            _pdf_safe_text(f"Model: {cls.get('model_name', 'N/A')} (v{cls.get('model_version', 'N/A')})"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
    else:
        reason = "; ".join(cls.get("errors") or ["Trained model unavailable."])
        pdf.multi_cell(0, 6, _pdf_safe_text(f"Classification Unavailable: {reason}"))
    pdf.ln(2)

    # Severity section
    sev = payload.get("severity", {})
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "3. Candidate Symptomatic-Area & Experimental Severity", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    if sev.get("available"):
        pdf.cell(
            0,
            6,
            _pdf_safe_text(f"Total Leaf Pixels: {sev.get('leaf_pixels'):,}  |  Candidate Affected Pixels: {sev.get('affected_pixels'):,}"),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.cell(
            0,
            6,
            _pdf_safe_text(
                f"Estimated Affected Area: {sev.get('affected_area_percent'):.2f}%  |  "
                f"Experimental Severity Band: {sev.get('severity_band')}"
            ),
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.multi_cell(
            0,
            5,
            _pdf_safe_text(
                "Formula: Affected Area (%) = (Candidate Infected Pixels inside Leaf / Total Leaf Pixels) * 100. "
                "Bands (Low <=5%, Moderate >5-20%, High >20-40%, Very High >40%) are provisional experimental categories."
            ),
        )
    else:
        reason = "; ".join(sev.get("errors") or ["Segmentation failed or unavailable."])
        pdf.multi_cell(0, 6, _pdf_safe_text(f"Severity Unavailable: {reason}"))
    pdf.ln(3)

    # Visual outputs grid
    image_items = [
        ("Original Image", vis.get("original_image")),
        ("Leaf Binary Mask", vis.get("leaf_binary_mask")),
        ("Candidate Lesion Mask", vis.get("lesion_binary_mask")),
        ("Final Overlay", vis.get("final_overlay")),
    ]
    available_imgs = [(label, arr) for label, arr in image_items if isinstance(arr, np.ndarray) and arr.size > 0]
    if available_imgs:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "4. Visual Analysis Stages", new_x="LMARGIN", new_y="NEXT")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            col_w = 88
            row_y = pdf.get_y()
            for idx, (label, arr) in enumerate(available_imgs):
                col = idx % 2
                if col == 0 and idx > 0:
                    row_y += 72
                if row_y > 220:
                    pdf.add_page()
                    row_y = pdf.get_y()
                x_pos = 12 + col * 96
                png_path = _save_temp_png(arr, tmp_dir, f"stage_{idx}")
                pdf.set_xy(x_pos, row_y)
                pdf.set_font("Helvetica", "B", 9)
                pdf.cell(col_w, 5, _pdf_safe_text(label), new_x="LMARGIN", new_y="NEXT")
                pdf.image(str(png_path), x=x_pos, y=row_y + 6, w=col_w, h=58, keep_aspect_ratio=True)
            pdf.set_xy(pdf.l_margin, row_y + 68)

    # Warnings & Disclaimer
    warnings = payload.get("warnings") or []
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "5. Warnings & Limitations", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    if warnings:
        for w in warnings:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 5, _pdf_safe_text(f"- {w}"))
    else:
        pdf.cell(0, 5, "- No extra runtime warnings recorded.", new_x="LMARGIN", new_y="NEXT")

    pdf.ln(2)
    pdf.set_x(pdf.l_margin)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, _pdf_safe_text(f"Disclaimer: {payload['disclaimer']}"))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return output_path


def generate_html_report(
    pipeline_result: dict[str, Any],
    output_path: Path,
) -> Path:
    """Fallback HTML report generator if PDF rendering is unavailable."""
    payload = build_json_report_payload(pipeline_result)
    meta = payload.get("image_metadata", {})
    cls = payload.get("classification", {})
    sev = payload.get("severity", {})

    cls_html = (
        f"{html.escape(str(cls.get('predicted_class')))} ({float(cls.get('confidence') or 0)*100:.2f}%)"
        if cls.get("available")
        else f"Unavailable ({html.escape('; '.join(cls.get('errors') or []))})"
    )
    sev_html = (
        f"{sev.get('affected_area_percent'):.2f}% - {html.escape(str(sev.get('severity_band')))} "
        f"({sev.get('affected_pixels')} / {sev.get('leaf_pixels')} px)"
        if sev.get("available")
        else f"Unavailable ({html.escape('; '.join(sev.get('errors') or []))})"
    )
    warnings_li = "".join(f"<li>{html.escape(str(w))}</li>" for w in payload.get("warnings", []))

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>PlantGuard Analysis Report</title></head>
<body style="font-family: Arial, sans-serif; max-width: 820px; margin: 24px auto;">
  <h1>PlantGuard - Leaf Analysis Report</h1>
  <p><strong>Generated:</strong> {html.escape(str(payload['generated_at']))} | <strong>Status:</strong> {html.escape(str(payload['status']))}</p>
  <h2>Input Image</h2>
  <p>Filename: {html.escape(str(meta.get('filename', 'N/A')))} | Dimensions: {meta.get('original_width', 'N/A')} x {meta.get('original_height', 'N/A')}</p>
  <h2>Disease Classification</h2>
  <p>{cls_html}</p>
  <h2>Severity Estimation (Experimental)</h2>
  <p>{sev_html}</p>
  <p>Formula: Affected Area (%) = (Candidate Infected Pixels / Total Leaf Pixels) * 100</p>
  <h2>Warnings</h2>
  <ul>{warnings_li or '<li>None</li>'}</ul>
  <p><em>{html.escape(str(payload['disclaimer']))}</em></p>
</body>
</html>
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(doc, encoding="utf-8")
    return output_path


def generate_reports(
    pipeline_result: dict[str, Any],
    output_dir: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate unique PDF (or HTML fallback) and JSON reports for an analysis result."""
    cfg = config or load_config()
    rep_cfg = cfg.get("reporting", {})
    target_dir = Path(output_dir) if output_dir else resolve_path(cfg.get("paths", {}).get("reports_dir", "outputs/reports"))
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_name = Path(str(pipeline_result.get("image_metadata", {}).get("filename", "analysis"))).stem
    safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in raw_name)[:40] or "analysis"
    unique_tag = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    base_name = f"plantguard_{safe_stem}_{unique_tag}"

    generated: dict[str, Any] = {"primary_report_path": None, "primary_format": None, "json_report_path": None}

    if bool(rep_cfg.get("generate_pdf", True)):
        pdf_path = target_dir / f"{base_name}.pdf"
        try:
            generate_pdf_report(pipeline_result, pdf_path)
            generated["primary_report_path"] = str(pdf_path)
            generated["primary_format"] = "pdf"
        except Exception as exc:
            logger.warning("PDF generation failed (%s); falling back to HTML report.", exc)
            html_path = target_dir / f"{base_name}.html"
            generate_html_report(pipeline_result, html_path)
            generated["primary_report_path"] = str(html_path)
            generated["primary_format"] = "html"

    if bool(rep_cfg.get("generate_json", True)):
        json_path = target_dir / f"{base_name}.json"
        payload = build_json_report_payload(pipeline_result)
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        generated["json_report_path"] = str(json_path)

    return generated
