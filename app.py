"""Streamlit UI entry point for PlantGuard."""

from __future__ import annotations

import hashlib
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_class_config, load_config, resolve_path
from src.plantguard.image_io import load_image
from src.plantguard.logging_config import setup_logging
from src.plantguard.pipeline import run_analysis_pipeline
from src.plantguard.report_generator import generate_reports
from src.plantguard.validation import PlantGuardValidationError

setup_logging()

st.set_page_config(
    page_title="PlantGuard — Plant Disease Detection & Severity Estimation",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
/* Global typography & spacing */
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
}

/* Style native st.title (h1) as part of our botanical header */
h1 {
    color: #14532d !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em !important;
    margin-bottom: 0.25rem !important;
}

/* Hero subtitle & badge strip */
.pg-hero-box {
    background: linear-gradient(135deg, #f0fdf4 0%, #ecfdf5 60%, #f8fafc 100%);
    border: 1px solid #bbf7d0;
    border-left: 5px solid #16a34a;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.25rem;
}
.pg-hero-text {
    color: #1e293b;
    font-size: 0.98rem;
    line-height: 1.55;
    margin: 0 0 0.65rem 0;
}
.pg-badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.pg-badge {
    display: inline-block;
    background: #ffffff;
    color: #166534;
    border: 1px solid #86efac;
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 600;
}
.pg-badge-neutral {
    background: #f1f5f9;
    color: #334155;
    border-color: #cbd5e1;
}

/* Result summary cards */
.pg-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    margin-bottom: 0.75rem;
}
.pg-card-title {
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748b;
    font-weight: 700;
    margin-bottom: 0.4rem;
}
.pg-card-value {
    font-size: 1.45rem;
    font-weight: 800;
    color: #0f172a;
    margin-bottom: 0.35rem;
    word-break: break-word;
}
.pg-pill {
    display: inline-block;
    padding: 0.22rem 0.75rem;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 700;
}
.pg-pill-low { background: #dcfce7; color: #166534; }
.pg-pill-moderate { background: #fef9c3; color: #854d0e; }
.pg-pill-high { background: #ffedd5; color: #9a3412; }
.pg-pill-veryhigh { background: #fee2e2; color: #991b1b; }
.pg-pill-na { background: #f1f5f9; color: #475569; }

/* Section headers */
.pg-section-header {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0f172a;
    border-bottom: 2px solid #e2e8f0;
    padding-bottom: 0.35rem;
    margin: 1.4rem 0 0.9rem 0;
}

/* Metadata key-value rows */
.pg-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.6rem;
    margin-bottom: 0.9rem;
}
.pg-meta-item {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 0.55rem 0.75rem;
}
.pg-meta-label {
    font-size: 0.74rem;
    color: #64748b;
    font-weight: 600;
    text-transform: uppercase;
}
.pg-meta-val {
    font-size: 0.95rem;
    color: #0f172a;
    font-weight: 700;
    word-break: break-all;
}

/* Subtle rounding on rendered images */
[data-testid="stImage"] img {
    border-radius: 8px;
    border: 1px solid #e2e8f0;
}
</style>
"""


@st.cache_data(show_spinner=False)
def _load_app_config() -> dict:
    return load_config()


def _get_supported_classes_summary(cfg: dict) -> tuple[bool, list[str], list[str]]:
    class_cfg = load_class_config(resolve_path(cfg.get("paths", {}).get("class_config_path", "config/class_config.json")))
    return (
        bool(class_cfg.get("inspected", False)),
        list(class_cfg.get("classes", [])),
        list(class_cfg.get("target_crops", [])),
    )


def _clear_stale_results() -> None:
    st.session_state.pop("analysis_result", None)
    st.session_state.pop("report_artifacts", None)


def _severity_pill_class(band: str) -> str:
    b = band.strip().lower()
    if b == "low":
        return "pg-pill-low"
    if b == "moderate":
        return "pg-pill-moderate"
    if b == "high":
        return "pg-pill-high"
    if b == "very high":
        return "pg-pill-veryhigh"
    return "pg-pill-na"


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    cfg = _load_app_config()
    inspected, supported_classes, target_crops = _get_supported_classes_summary(cfg)
    supported_exts = [
        ext.lstrip(".")
        for ext in cfg.get("image", {}).get("supported_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"])
    ]

    # Header (keep native st.title for accessibility and AppTest compatibility)
    st.title("PlantGuard — Plant Disease Detection and Severity Estimation")

    cls_badge = f"{len(supported_classes)} Inspected Classes" if inspected and supported_classes else "DIP Pipeline Ready"
    crops_text = ", ".join(target_crops) if target_crops else "Selected Leaf Crops"
    st.markdown(
        f"""
        <div class="pg-hero-box">
          <p class="pg-hero-text">
            Explainable <strong>Digital Image Processing (DIP)</strong> &amp; <strong>Deep Learning</strong> leaf symptom analyzer.
            Inspects visible RGB/HSV leaf features across preprocessing, leaf extraction, disease classification,
            candidate lesion segmentation, and experimental affected-area estimation.
          </p>
          <div class="pg-badge-row">
            <span class="pg-badge">{html.escape(cls_badge)}</span>
            <span class="pg-badge">Crops: {html.escape(crops_text)}</span>
            <span class="pg-badge pg-badge-neutral">Visible Symptoms Only · Not a Confirmed Diagnosis</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Supported Classes & Capture Guidelines", expanded=False):
        st.markdown(
            "- **Capture tip:** Upload a clear, well-lit photograph containing a **single primary leaf**.\n"
            "- **Non-diagnostic notice:** PlantGuard analyzes visible image symptoms only. It does **not** "
            "provide a confirmed agricultural diagnosis or recommend pesticides/treatments."
        )
        if inspected and supported_classes:
            st.markdown(f"**Inspected classes ({len(supported_classes)}):** " + ", ".join(f"`{c}`" for c in supported_classes))
        else:
            st.info(
                "No inspected dataset class list is loaded yet (`config/class_config.json`). "
                "The DIP pipeline still runs on uploaded images; classification requires running dataset preparation and training."
            )

    # Sidebar controls
    with st.sidebar:
        st.header("Analysis Controls")
        st.caption("Default settings are tuned for single-leaf analysis.")

        model_choice = st.selectbox(
            "Classifier Architecture",
            options=["mobilenetv2", "baseline_cnn"],
            index=0 if cfg.get("classification", {}).get("active_model_type", "mobilenetv2") == "mobilenetv2" else 1,
            help="MobileNetV2 Transfer Learning is recommended for higher accuracy.",
        )

        with st.expander("Advanced DIP Parameters", expanded=False):
            default_filter = st.selectbox(
                "Noise reduction filter",
                options=["gaussian", "median", "none"],
                index=0,
            )
            use_clahe = st.checkbox(
                "Use CLAHE-enhanced image for segmentation",
                value=bool(cfg.get("preprocessing", {}).get("use_clahe_for_segmentation", False)),
            )
            leaf_method = st.selectbox(
                "Leaf segmentation method",
                options=["combined_hsv_otsu", "hsv_only", "otsu", "kmeans"],
                index=0,
            )
            leaf_morph_k = st.slider("Leaf morphology kernel size", min_value=3, max_value=11, value=5, step=2)
            lesion_method = st.selectbox(
                "Candidate lesion method",
                options=["hsv_threshold", "kmeans"],
                index=0,
            )
            lesion_morph_k = st.slider("Lesion morphology kernel size", min_value=3, max_value=9, value=3, step=2)

        st.divider()
        if st.button("Reset / Analyze Another Image", use_container_width=True):
            _clear_stale_results()
            st.session_state["uploader_nonce"] = st.session_state.get("uploader_nonce", 0) + 1
            st.rerun()

        st.caption("CEN 444 — Digital Image Processing Laboratory")

    # Section 1: Image Upload
    st.markdown('<div class="pg-section-header">1. Upload Leaf Image</div>', unsafe_allow_html=True)
    max_mb = cfg.get("image", {}).get("max_upload_size_mb", 15)
    st.caption(f"Supported formats: {', '.join(e.upper() for e in supported_exts)} · Max size: {max_mb} MB")

    uploader_key = f"plantguard_uploader_{st.session_state.get('uploader_nonce', 0)}"
    uploaded_file = st.file_uploader(
        "Drag and drop or browse a leaf photograph",
        type=supported_exts,
        key=uploader_key,
    )

    if uploaded_file is None:
        _clear_stale_results()
        st.info("Upload a leaf image above to inspect preprocessing, segmentation, disease prediction, and severity.")
        _render_about_limitations()
        return

    raw_bytes = uploaded_file.getvalue()
    file_sig = (uploaded_file.name, len(raw_bytes), hashlib.sha256(raw_bytes).hexdigest())

    if st.session_state.get("current_file_sig") != file_sig:
        st.session_state["current_file_sig"] = file_sig
        _clear_stale_results()

    try:
        loaded_preview = load_image(raw_bytes, filename=uploaded_file.name, config=cfg)
    except PlantGuardValidationError as exc:
        _clear_stale_results()
        st.error(f"Invalid image upload: {exc}")
        _render_about_limitations()
        return

    col_orig, col_info = st.columns([1.15, 1.0], gap="large")
    with col_orig:
        st.image(loaded_preview.original_rgb, caption=f"Uploaded: {loaded_preview.filename}", width="stretch")
    with col_info:
        st.markdown(
            f"""
            <div class="pg-meta-grid">
              <div class="pg-meta-item">
                <div class="pg-meta-label">Filename</div>
                <div class="pg-meta-val">{html.escape(loaded_preview.filename)}</div>
              </div>
              <div class="pg-meta-item">
                <div class="pg-meta-label">Dimensions</div>
                <div class="pg-meta-val">{loaded_preview.original_width} × {loaded_preview.original_height} px</div>
              </div>
              <div class="pg-meta-item">
                <div class="pg-meta-label">Color Mode</div>
                <div class="pg-meta-val">{html.escape(loaded_preview.original_mode)}</div>
              </div>
              <div class="pg-meta-item">
                <div class="pg-meta-label">File Size</div>
                <div class="pg-meta-val">{loaded_preview.file_size_bytes / 1024:.1f} KB</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for w in loaded_preview.warnings:
            st.warning(w)

        analyze_clicked = st.button("Analyze Image", type="primary", use_container_width=True)

    if analyze_clicked:
        model_rel = (
            cfg.get("classification", {}).get("mobilenet_model_path", "models/classification/mobilenetv2.keras")
            if model_choice == "mobilenetv2"
            else cfg.get("classification", {}).get("baseline_cnn_model_path", "models/classification/baseline_cnn.keras")
        )
        with st.spinner("Running preprocessing, segmentation, classification, and severity estimation..."):
            result = run_analysis_pipeline(
                raw_bytes,
                filename=uploaded_file.name,
                config=cfg,
                preprocessing_overrides={
                    "default_filter": default_filter,
                    "use_clahe_for_segmentation": use_clahe,
                },
                leaf_seg_overrides={
                    "method": leaf_method,
                    "morph_kernel_size": leaf_morph_k,
                },
                lesion_seg_overrides={
                    "method": lesion_method,
                    "morph_kernel_size": lesion_morph_k,
                },
                model_path=resolve_path(model_rel),
            )
            st.session_state["analysis_result"] = result
            if result.get("status") != "validation_error":
                st.session_state["report_artifacts"] = generate_reports(result, config=cfg)

    result = st.session_state.get("analysis_result")
    if result is None:
        _render_about_limitations()
        return

    if result.get("status") == "validation_error":
        st.error(result.get("error", "Image validation failed."))
        _render_about_limitations()
        return

    if result.get("warnings"):
        with st.expander(f"Warnings & Notices ({len(result['warnings'])})", expanded=False):
            for warn in result["warnings"]:
                st.warning(warn)

    # Section 2: Classification & Experimental Severity Summary
    st.markdown('<div class="pg-section-header">2. Classification &amp; Experimental Severity Summary</div>', unsafe_allow_html=True)
    col_cls, col_sev = st.columns(2, gap="large")

    cls = result.get("classification", {})
    with col_cls:
        if cls.get("available"):
            pred_label = str(cls.get("predicted_class")).replace("_", " ")
            conf_val = float(cls.get("confidence") or 0.0)
            conf_pct = conf_val * 100.0
            st.markdown(
                f"""
                <div class="pg-card">
                  <div class="pg-card-title">Disease Classification (Model Prediction)</div>
                  <div class="pg-card-value">{html.escape(pred_label)}</div>
                  <div>Confidence Score: <strong>{conf_pct:.2f}%</strong> · Model: <code>{html.escape(str(cls.get('model_name')))}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(conf_val, 0.0), 1.0))
            if cls.get("low_confidence_warning"):
                st.warning("Low prediction confidence — input may be ambiguous or outside trained classes.")
            if cls.get("ranked_scores"):
                with st.expander("Top Ranked Class Scores"):
                    top_df = pd.DataFrame(cls["ranked_scores"]).head(5)
                    st.dataframe(
                        top_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "class_name": "Class",
                            "score": st.column_config.NumberColumn("Score", format="%.4f"),
                            "percent": st.column_config.ProgressColumn("Confidence (%)", min_value=0, max_value=100, format="%.2f%%"),
                        },
                    )
        else:
            st.markdown(
                """
                <div class="pg-card">
                  <div class="pg-card-title">Disease Classification</div>
                  <div class="pg-card-value">Unavailable</div>
                  <div>No trained model or class mapping loaded.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for err in cls.get("errors", []):
                st.caption(f"Reason: {err}")
            if cls.get("setup_instructions"):
                st.code(cls["setup_instructions"], language="powershell")

    sev = result.get("severity", {})
    with col_sev:
        if sev.get("available"):
            band = str(sev.get("severity_band"))
            pill_cls = _severity_pill_class(band)
            pct = float(sev.get("affected_area_percent") or 0.0)
            st.markdown(
                f"""
                <div class="pg-card">
                  <div class="pg-card-title">Candidate Symptomatic Area (Experimental)</div>
                  <div class="pg-card-value">{pct:.2f}% &nbsp;<span class="pg-pill {pill_cls}">{html.escape(band)}</span></div>
                  <div>Leaf Pixels: <strong>{sev.get('leaf_pixels'):,}</strong> · Candidate Affected: <strong>{sev.get('affected_pixels'):,}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(min(max(pct / 100.0, 0.0), 1.0))
            st.caption(
                "Formula: `Affected Area (%) = (Candidate Infected Pixels / Total Leaf Pixels) × 100`. "
                "Bands (`0–5% Low`, `>5–20% Moderate`, `>20–40% High`, `>40% Very High`) are provisional "
                "experimental image-area categories, not biological disease severity."
            )
        else:
            st.markdown(
                """
                <div class="pg-card">
                  <div class="pg-card-title">Candidate Symptomatic Area (Experimental)</div>
                  <div class="pg-card-value">Unavailable &nbsp;<span class="pg-pill pg-pill-na">Unavailable</span></div>
                  <div>Severity estimation stopped because leaf segmentation failed.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            for err in sev.get("errors", []):
                st.caption(f"Reason: {err}")

    # Section 3: Explainable DIP Intermediate Stages
    st.markdown('<div class="pg-section-header">3. Explainable Processing Stages</div>', unsafe_allow_html=True)
    vis = result.get("visualizations", {})
    tab_final, tab_lesion, tab_leaf, tab_hsv, tab_prep = st.tabs(
        ["Final Annotated Result", "Candidate Lesion & Overlay", "Leaf Extraction", "HSV Color Analysis", "Preprocessing"]
    )

    with tab_final:
        col_f1, col_f2 = st.columns([1.3, 1.0], gap="large")
        with col_f1:
            st.image(vis["final_annotated_result"], caption="Final Annotated Summary", width="stretch")
        with col_f2:
            st.markdown("**Stage Processing Times (ms)**")
            timings = result.get("timings", {})
            if timings:
                t_df = pd.DataFrame(
                    [{"Stage": k.replace("_ms", "").replace("_", " ").title(), "Time (ms)": v} for k, v in timings.items()]
                )
                st.dataframe(t_df, use_container_width=True, hide_index=True)

    with tab_lesion:
        lesion_info = result.get("lesion_segmentation", {})
        c1, c2 = st.columns(2, gap="medium")
        c1.image(vis["lesion_binary_mask"], caption="Candidate Lesion Binary Mask (Restricted to Leaf)", width="stretch")
        c2.image(vis["final_overlay"], caption="Overlay (Red = Candidate Symptoms · Green = Leaf Boundary)", width="stretch")
        if lesion_info.get("success"):
            st.caption(
                f"Method: `{lesion_info.get('method')}` · Candidate Affected Pixels: `{lesion_info.get('lesion_pixel_count'):,}`"
            )
        else:
            st.warning("Candidate lesion segmentation unavailable: " + "; ".join(lesion_info.get("errors", [])))

    with tab_leaf:
        leaf_info = result.get("leaf_segmentation", {})
        c1, c2, c3 = st.columns(3, gap="medium")
        c1.image(vis["leaf_binary_mask"], caption="Leaf Binary Mask (0 / 255)", width="stretch")
        c2.image(vis["background_removed_leaf"], caption="Background-Removed Leaf", width="stretch")
        c3.image(vis["leaf_contour_image"], caption="Leaf Boundary & Bounding Box", width="stretch")
        if leaf_info.get("success"):
            st.caption(
                f"Method: `{leaf_info.get('method')}` · Leaf Pixels: `{leaf_info.get('leaf_pixel_count'):,}` · "
                f"Bounding Box: `{leaf_info.get('bounding_box')}`"
            )
        else:
            st.error("Leaf extraction failed: " + "; ".join(leaf_info.get("errors", [])))

    with tab_hsv:
        c1, c2 = st.columns([1.0, 1.2], gap="large")
        c1.image(vis["hsv_visualization"], caption="HSV Hue Visualization", width="stretch")
        with c2:
            st.markdown("**Color Threshold Proportions (%)**")
            props = result["color_analysis"].get("tissue_proportions_percent", {})
            if props:
                p_df = pd.DataFrame(
                    [{"Tissue Color": k.replace("_percent", "").title(), "Share (%)": v} for k, v in props.items()]
                )
                st.dataframe(p_df, use_container_width=True, hide_index=True)
            with st.expander("Raw HSV Channel Statistics"):
                st.json(result["color_analysis"].get("channel_stats", {}))

    with tab_prep:
        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.image(vis["resized_image"], caption="Resized Working Image", width="stretch")
        c2.image(vis["gaussian_image"], caption="Gaussian Filtered", width="stretch")
        c3.image(vis["median_image"], caption="Median Filtered", width="stretch")
        c4.image(vis["clahe_image"], caption="CLAHE (LAB L-Channel)", width="stretch")
        st.caption(f"Active preprocessing path for segmentation: `{result['preprocessing']['selected_method']}`")

    # Section 4: Download Report
    st.markdown('<div class="pg-section-header">4. Download Analysis Report</div>', unsafe_allow_html=True)
    rep = st.session_state.get("report_artifacts") or {}
    c_dl1, c_dl2 = st.columns(2, gap="medium")
    primary_path = rep.get("primary_report_path")
    primary_fmt = rep.get("primary_format", "pdf")
    if primary_path and Path(primary_path).exists():
        mime = "application/pdf" if primary_fmt == "pdf" else "text/html"
        with c_dl1:
            st.download_button(
                label=f"Download {primary_fmt.upper()} Report",
                data=Path(primary_path).read_bytes(),
                file_name=Path(primary_path).name,
                mime=mime,
                use_container_width=True,
            )

    json_path = rep.get("json_report_path")
    if json_path and Path(json_path).exists():
        with c_dl2:
            st.download_button(
                label="Download JSON Summary",
                data=Path(json_path).read_bytes(),
                file_name=Path(json_path).name,
                mime="application/json",
                use_container_width=True,
            )

    _render_about_limitations()


def _render_about_limitations() -> None:
    st.divider()
    with st.expander("About PlantGuard & Known Limitations", expanded=False):
        st.markdown(
            """
- **Dataset Sources:** Investigates PlantVillage (controlled backgrounds) and PlantDoc (varied field backgrounds).
- **Visible Symptoms Only:** Both classification and color/clustering lesion segmentation operate strictly on visible RGB/HSV appearance.
- **Segmentation Limitations:** Shadows, glare, natural leaf aging, or soil inside the leaf boundary may be flagged as candidate symptomatic pixels.
- **Classification Limitations:** Models cannot reliably identify classes outside their training set, and softmax confidence is not calibrated probability.
- **Experimental Severity Bands:** `0–5% Low`, `>5–20% Moderate`, `>20–40% High`, `>40% Very High` measure image pixel area only, not biological disease severity.
- **Disclaimer:** No confirmed agricultural diagnosis or pesticide/treatment recommendation is made.
            """
        )


if __name__ == "__main__":
    main()
