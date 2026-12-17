"""Generate a 10-page technical project report PDF for PlantGuard."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from fpdf import FPDF
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.plantguard.pipeline import run_analysis_pipeline


def _safe(text: str) -> str:
    """Sanitize characters outside Latin-1 for standard built-in FPDF fonts."""
    return (
        str(text)
        .replace("\u2014", "-")
        .replace("\u2013", "-")
        .replace("\u00d7", "x")
        .replace("\u2264", "<=")
        .replace("\u2265", ">=")
        .encode("latin-1", errors="replace")
        .decode("latin-1")
    )


class PlantGuardReportPDF(FPDF):
    """Custom 10-page FPDF document with running header and footer."""

    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, _safe("PlantGuard - CEN 444 Digital Image Processing Laboratory"), align="L")
        self.ln(2)
        self.set_draw_color(203, 213, 225)
        self.line(12, 16, 198, 16)
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8.5)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, _safe(f"Page {self.page_no()} of 10"), align="C")

    def section_h1(self, title: str) -> None:
        self.set_font("Helvetica", "B", 15)
        self.set_text_color(20, 83, 45)
        self.cell(0, 9, _safe(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(22, 163, 74)
        self.line(12, self.get_y(), 198, self.get_y())
        self.ln(3)
        self.set_text_color(15, 23, 42)

    def section_h2(self, title: str) -> None:
        self.set_font("Helvetica", "B", 11.5)
        self.set_text_color(15, 118, 110)
        self.cell(0, 7, _safe(title), new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(15, 23, 42)

    def body_p(self, text: str, size: float = 10.0) -> None:
        self.set_font("Helvetica", "", size)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 5.2, _safe(text))
        self.ln(2)

    def bullet(self, lead: str, text: str) -> None:
        self.set_font("Helvetica", "B", 9.8)
        self.set_text_color(15, 23, 42)
        self.set_x(14)
        self.multi_cell(0, 5.0, _safe(f"- {lead}: "), new_x="LMARGIN", new_y="NEXT")
        # Compact inline bullet
        self.set_y(self.get_y() - 5.0)
        self.set_x(14)
        self.set_font("Helvetica", "", 9.8)
        self.multi_cell(0, 5.0, _safe(f"- {lead}: {text}"))
        self.ln(0.8)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[float]) -> None:
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(240, 253, 244)
        self.set_text_color(20, 83, 45)
        for h, w in zip(headers, col_widths):
            self.cell(w, 7, _safe(h), border=1, fill=True, align="L")
        self.ln()
        self.set_font("Helvetica", "", 8.8)
        self.set_text_color(30, 41, 59)
        for r in rows:
            for val, w in zip(r, col_widths):
                self.cell(w, 6.5, _safe(val), border=1, align="L")
            self.ln()
        self.ln(3)


def build_report(output_path: Path) -> Path:
    eval_dir = PROJECT_ROOT / "outputs" / "evaluation"
    seg_eval = json.loads((eval_dir / "segmentation_severity_eval.json").read_text(encoding="utf-8"))
    rt_eval = json.loads((eval_dir / "runtime_benchmark.json").read_text(encoding="utf-8"))
    class_cfg = json.loads((PROJECT_ROOT / "config" / "class_config.json").read_text(encoding="utf-8"))

    pdf = PlantGuardReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(12, 18, 12)
    pdf.set_auto_page_break(auto=False)

    # =========================================================================
    # PAGE 1: Title Page & Executive Summary
    # =========================================================================
    pdf.add_page()
    pdf.set_fill_color(240, 253, 244)
    pdf.rect(12, 18, 186, 46, style="F")
    pdf.set_y(24)
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(20, 83, 45)
    pdf.cell(0, 12, "PlantGuard", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 12.5)
    pdf.set_text_color(15, 23, 42)
    pdf.cell(
        0,
        8,
        "An Intelligent Plant Disease Detection, Segmentation and Severity Estimation System",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(71, 85, 105)
    pdf.cell(
        0,
        7,
        "CEN 444 - Digital Image Processing Laboratory | Complex Computing Problem (CCP)",
        align="C",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_y(72)

    pdf.section_h1("1. Executive Summary")
    pdf.body_p(
        "PlantGuard is a modular Python computer-vision and machine-learning prototype that analyzes "
        "plant leaf photographs through an explainable, end-to-end Digital Image Processing (DIP) and "
        "deep-learning pipeline. Rather than acting as a black-box classifier that outputs only a label, "
        "PlantGuard exposes every intermediate stage: input validation, aspect-ratio-preserving resizing, "
        "noise filtering, LAB-space CLAHE contrast enhancement, HSV color analysis, leaf mask extraction, "
        "leaf-restricted candidate lesion segmentation, experimental affected-area estimation, and automated "
        "PDF/JSON report export."
    )
    pdf.body_p(
        "Important Non-Diagnostic Scope: PlantGuard analyzes visible image symptoms only. It does not "
        "provide a confirmed agricultural diagnosis, does not recommend pesticides or chemical treatments, "
        "and does not equate 2D image pixel area with biological disease severity."
    )

    pdf.section_h2("1.1 Core Technology Stack")
    pdf.add_table(
        ["Component", "Technology", "Role in PlantGuard"],
        [
            ["DIP & Masking", "OpenCV 5.0, NumPy, Pillow", "Safe RGB I/O, Gaussian/Median, LAB CLAHE, HSV, Otsu, morphology"],
            ["Deep Learning", "TensorFlow / Keras 2.22", "Baseline CNN and MobileNetV2 transfer-learning classifiers"],
            ["Data & Metrics", "Pandas, scikit-learn, Matplotlib", "Dataset auditing, duplicate-safe splits, confusion matrices, plots"],
            ["Interface & Export", "Streamlit 1.68, fpdf2 2.9, PyYAML", "Interactive web UI, centralized config, PDF/JSON reports"],
            ["Quality Assurance", "pytest 9.2", "40 automated unit & integration tests across all modules"],
        ],
        [36, 56, 94],
    )

    # =========================================================================
    # PAGE 2: System Architecture & Pipeline Flow
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("2. System Architecture & End-to-End Pipeline")
    pdf.body_p(
        "PlantGuard enforces strict separation of concerns across configuration (config.yaml, config/settings.py), "
        "core processing (src/plantguard/), dataset preparation and training (training/), CLI utilities (scripts/), "
        "automated tests (tests/), and the Streamlit user interface (app.py)."
    )

    pdf.section_h2("2.1 Conceptual Processing Flow")
    pdf.add_table(
        ["Stage", "Module", "Key Input -> Output & Safety Guard"],
        [
            ["1. Load & Validate", "image_io.py, validation.py", "File/bytes -> RGB uint8; rejects corrupt, empty, oversized"],
            ["2. Preprocessing", "preprocessing.py", "RGB -> 256x256 letterbox, Gaussian/Median, LAB CLAHE"],
            ["3. Classification", "classification.py", "RGB -> Cached Keras model prediction + ranked scores"],
            ["4. Leaf Extraction", "leaf_segmentation.py", "Preprocessed RGB -> Binary leaf mask (0/255) & contour"],
            ["5. HSV Color Analysis", "color_analysis.py", "Working RGB -> HSV stats & green/yellow/brown/dark shares"],
            ["6. Lesion Candidates", "lesion_segmentation.py", "Leaf-masked RGB -> Candidate mask strictly inside leaf"],
            ["7. Severity Estimate", "severity.py", "Leaf & lesion masks -> Affected % & provisional band"],
            ["8. Visuals & Report", "visualization.py, report_generator.py", "All stage arrays -> Overlay, annotated summary, PDF & JSON"],
        ],
        [36, 52, 98],
    )

    pdf.section_h2("2.2 Four Distinct Outputs (Never Interchangeable)")
    pdf.bullet("1. Disease Classification", "Softmax class prediction and confidence score from the trained CNN or MobileNetV2 model. Missing models return an explicit Unavailable status without fabricated predictions.")
    pdf.bullet("2. Leaf Segmentation", "Binary mask (255 = leaf, 0 = background) isolating the primary leaf. If leaf extraction fails, downstream lesion segmentation and severity estimation stop safely.")
    pdf.bullet("3. Candidate Lesion Segmentation", "Pixels flagged inside the leaf mask via HSV thresholding or K-means clustering. Labeled strictly as candidate visible symptoms, never confirmed infection.")
    pdf.bullet("4. Experimental Severity Estimation", "Ratio of candidate affected pixels inside the leaf to total leaf pixels, mapped to provisional bands.")

    # =========================================================================
    # PAGE 3: Datasets, Auditing & Duplicate-Safe Splitting
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("3. Dataset Inspection & Duplicate-Safe Splitting")
    pdf.body_p(
        "Two public datasets were investigated: PlantVillage (spMohanty/PlantVillage-Dataset, uniform studio "
        "backgrounds) and PlantDoc (pratikkayal/PlantDoc-Dataset, CC-BY-4.0, natural field backgrounds). "
        "Initially, 13 Tomato and Potato classes (21,279 images) were inspected and trained; the dataset scope "
        "was subsequently expanded to 20 inspected classes (28,760 readable images, 0 corrupt files) spanning "
        "Tomato (10), Apple (4), Potato (3), Bell Pepper (2), and Squash (1)."
    )
    pdf.body_p(
        "To prevent data leakage across splits, training/inspect_dataset.py computes exact SHA-256 file hashes "
        "and 64-bit perceptual difference hashes (dHash). training/prepare_dataset.py groups exact duplicates and "
        "near-duplicates (Hamming distance <= 4) into a shared group_id and applies StratifiedGroupKFold for a "
        "70% / 15% / 15% split (19,833 train / 3,970 val / 3,969 test on the 20-class PlantVillage pool)."
    )
    dist_png = eval_dir / "class_distribution.png"
    if dist_png.exists():
        pdf.image(str(dist_png), x=14, y=pdf.get_y() + 2, w=182, h=128, keep_aspect_ratio=True)
        pdf.set_y(pdf.get_y() + 134)
    pdf.set_font("Helvetica", "I", 8.8)
    pdf.cell(0, 5, "Figure 1: Inspected 20-class PlantVillage and PlantDoc image distribution (28,760 readable images).", align="C")

    # =========================================================================
    # PAGE 4: Image Validation, Preprocessing & HSV Analysis
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("4. Image Validation, Preprocessing & HSV Analysis")
    pdf.section_h2("4.1 Safe Image Loading & Input Validation")
    pdf.body_p(
        "Uploaded images (JPG, JPEG, PNG, BMP, TIFF) are decoded via Pillow with EXIF orientation correction. "
        "Grayscale images are promoted to 3-channel RGB, and RGBA/transparent PNGs are composited onto a clean "
        "white background. Validation rejects 0-byte, corrupt, oversized (>15 MB or >6000 px), or sub-32 px "
        "files, and emits a warning when pixel standard deviation is < 3.0 (blank or uniform image)."
    )

    pdf.section_h2("4.2 Digital Image Preprocessing")
    pdf.body_p(
        "To avoid distorting leaf geometry, resize_with_aspect_ratio() scales images to 256x256 while preserving "
        "aspect ratio and tracks non-padding pixels in a binary valid_content_mask. Three configurable operations "
        "are computed and exposed for comparison: Gaussian smoothing (5x5), Median filtering (5x5, for impulse "
        "noise), and Contrast Limited Adaptive Histogram Equalization (CLAHE, clip limit 2.0, 8x8 tiles) applied "
        "strictly to the CIE LAB L (lightness) channel so hue is not corrupted."
    )

    pdf.section_h2("4.3 RGB-to-HSV Color Space Analysis")
    pdf.body_p(
        "OpenCV HSV represents Hue in [0, 179], Saturation in [0, 255], and Value in [0, 255]. Separating Hue "
        "(chromaticity) from Value (brightness) enables explainable thresholding of green leaf tissue (H: 25-95), "
        "yellow chlorosis (H: 15-34), brown lesions (H: 5-24), and dark necrotic regions (V <= 65)."
    )

    # =========================================================================
    # PAGE 5: Leaf Segmentation & Candidate Lesion Segmentation
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("5. Leaf Extraction & Candidate Lesion Segmentation")
    pdf.body_p(
        "Leaf segmentation (leaf_segmentation.py) isolates the primary leaf from the background using a "
        "configurable method (default: combined_hsv_otsu, combining plant-tissue HSV range with Otsu "
        "thresholding on saturation and LAB 'a' green-red contrast), followed by morphological opening/closing, "
        "internal hole filling, and contour validation. Masks covering <2% or >95% of valid content are flagged as "
        "segmentation failures so severity is never computed on an invalid mask."
    )
    pdf.body_p(
        "Candidate lesion segmentation (lesion_segmentation.py) operates strictly inside the validated leaf mask "
        "using bitwise_and(candidate_lesion_mask, leaf_mask). Connected components smaller than 12 px are filtered "
        "to suppress isolated sensor noise while preserving small genuine leaf spots."
    )

    # Generate a real-image DIP stage visual strip for the report
    test_csv = PROJECT_ROOT / "data" / "splits" / "test_manifest.csv"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sample_row = None
        if test_csv.exists():
            import pandas as pd
            tdf = pd.read_csv(test_csv)
            eb = tdf[tdf["class_label"] == "Tomato_Early_blight"]
            if not eb.empty:
                sample_row = eb.iloc[0]["image_path"]
        if sample_row and Path(sample_row).exists():
            res = run_analysis_pipeline(sample_row)
            vis = res.get("visualizations", {})
            stages = [
                ("Original", vis.get("original_image")),
                ("Leaf Mask", vis.get("leaf_binary_mask")),
                ("Lesion Mask", vis.get("lesion_binary_mask")),
                ("Final Overlay", vis.get("final_overlay")),
            ]
            col_w = 43
            y_img = pdf.get_y() + 4
            for i, (lbl, arr) in enumerate(stages):
                if isinstance(arr, np.ndarray) and arr.size > 0:
                    p = tmp_dir / f"dip_{i}.png"
                    Image.fromarray(arr, mode="L" if arr.ndim == 2 else "RGB").save(p)
                    x_pos = 12 + i * 47
                    pdf.set_xy(x_pos, y_img)
                    pdf.set_font("Helvetica", "B", 9)
                    pdf.cell(col_w, 5, lbl, align="C")
                    pdf.image(str(p), x=x_pos, y=y_img + 6, w=col_w, h=43, keep_aspect_ratio=True)
            pdf.set_y(y_img + 53)
            sev_r = res.get("severity", {})
            pdf.set_font("Helvetica", "I", 8.8)
            pdf.multi_cell(
                0,
                5,
                _safe(
                    f"Figure 2: Real PlantVillage Tomato_Early_blight sample processed through DIP stages. "
                    f"Leaf={sev_r.get('leaf_pixels')} px, Candidate Affected={sev_r.get('affected_pixels')} px "
                    f"({sev_r.get('affected_area_percent')}% - {sev_r.get('severity_band')})."
                ),
            )

    # =========================================================================
    # PAGE 6: Experimental Severity Estimation & Segmentation Evaluation
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("6. Experimental Severity Estimation & Evaluation")
    pdf.section_h2("6.1 Formula & Provisional Severity Bands")
    pdf.body_p(
        "Severity is computed strictly over the intersection of the candidate lesion mask and the leaf mask: "
        "Affected Area (%) = (Infected Pixels / Total Leaf Pixels) * 100. Exact boundary rules map values to "
        "four provisional experimental bands: 0%-5.00% -> Low; >5.00%-20.00% -> Moderate; >20.00%-40.00% -> High; "
        ">40.00% -> Very High. If leaf or lesion segmentation fails, severity returns 'Unavailable' rather than 0%."
    )

    pdf.section_h2("6.2 Segmentation (IoU/Dice) & Severity MAE Results")
    syn = seg_eval.get("synthetic_ground_truth", {})
    real = seg_eval.get("real_semi_automated_reference", {})
    pdf.add_table(
        ["Evaluation Subset", "Leaf IoU", "Leaf Dice", "Lesion IoU", "Lesion Dice", "Severity MAE (pp)"],
        [
            [
                f"Synthetic Ground Truth (n={syn.get('severity', {}).get('count', 2)})",
                f"{syn.get('segmentation', {}).get('leaf_segmentation', {}).get('mean_iou', 0):.4f}",
                f"{syn.get('segmentation', {}).get('leaf_segmentation', {}).get('mean_dice', 0):.4f}",
                f"{syn.get('segmentation', {}).get('lesion_segmentation', {}).get('mean_iou', 0):.4f}",
                f"{syn.get('segmentation', {}).get('lesion_segmentation', {}).get('mean_dice', 0):.4f}",
                f"{syn.get('severity', {}).get('mae_percentage_points', 0):.4f}",
            ],
            [
                f"Real PV Semi-Auto Ref (n={real.get('severity', {}).get('count', 5)})",
                f"{real.get('segmentation', {}).get('leaf_segmentation', {}).get('mean_iou', 0):.4f}",
                f"{real.get('segmentation', {}).get('leaf_segmentation', {}).get('mean_dice', 0):.4f}",
                f"{real.get('segmentation', {}).get('lesion_segmentation', {}).get('mean_iou', 0):.4f}",
                f"{real.get('segmentation', {}).get('lesion_segmentation', {}).get('mean_dice', 0):.4f}",
                f"{real.get('severity', {}).get('mae_percentage_points', 0):.4f}",
            ],
        ],
        [62, 22, 22, 24, 24, 32],
    )
    pdf.body_p(
        "On synthetic ground truth, leaf and lesion segmentation closely match exact reference masks (MAE = 0.34 pp). "
        "On the 5 real-image GrabCut + CIE LAB reference masks, leaf extraction achieves 0.8792 mean IoU, whereas "
        "lesion IoU is 0.4700 (MAE = 15.46 pp), largely because dark shadowed regions on the healthy tomato leaf "
        "were flagged as candidate symptoms (29.19% vs. 0% reference). This empirically demonstrates why "
        "color-based candidate masks must be interpreted cautiously."
    )

    # =========================================================================
    # PAGE 7: Disease Classification Models & Training Curves
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("7. Disease Classification Models & Training")
    pdf.body_p(
        "Two architectures were implemented in training/: (1) a custom 3-block Baseline CNN with BatchNorm, "
        "GlobalAveragePooling2D, and Dropout(0.35), and (2) MobileNetV2 transfer learning with ImageNet weights, "
        "frozen-base head training followed by upper-layer fine-tuning (top 30 layers at lr=1e-4). Both models "
        "use class-balanced weights and moderate training-only augmentation (with explicit value_range=(-1, 1) "
        "for MobileNetV2 RandomContrast)."
    )
    pdf.add_table(
        ["Model (13-Class Benchmark)", "Input", "PV Test Acc (n=2900)", "Macro-F1", "Weighted-F1", "Inf. (ms/img)"],
        [
            ["Baseline CNN (6 epochs)", "128x128", "74.69%", "0.7263", "0.7533", "5.54"],
            ["MobileNetV2 (8+5, Colab T4)", "224x224", "97.14%", "0.9687", "0.9715", "22.32"],
        ],
        [52, 20, 34, 24, 26, 30],
    )
    curves_png = eval_dir / "mobilenetv2_training_curves.png"
    if curves_png.exists():
        pdf.image(str(curves_png), x=16, y=pdf.get_y() + 2, w=178, h=85, keep_aspect_ratio=True)
        pdf.set_y(pdf.get_y() + 90)
    pdf.set_font("Helvetica", "I", 8.8)
    pdf.cell(0, 5, "Figure 3: MobileNetV2 accuracy and loss curves (8 head epochs + 5 fine-tuning epochs on T4 GPU).", align="C")

    # =========================================================================
    # PAGE 8: Confusion Matrices & Cross-Domain Generalization
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("8. Confusion Matrices & Cross-Domain Analysis")
    pdf.body_p(
        "Figure 4 compares the held-out PlantVillage test confusion matrices (n=2,900) for Baseline CNN and "
        "MobileNetV2. MobileNetV2 resolves nearly all inter-class confusions, achieving >=0.94 F1 on Potato Early "
        "Blight (0.99), Tomato Healthy (0.97), Tomato Yellow Leaf Curl Virus (0.96), and Tomato Bacterial Spot (0.94)."
    )
    cm_cnn = eval_dir / "baseline_cnn_test_confusion_matrix.png"
    cm_mn = eval_dir / "mobilenetv2_test_confusion_matrix.png"
    y_cm = pdf.get_y() + 2
    if cm_cnn.exists():
        pdf.image(str(cm_cnn), x=12, y=y_cm, w=90, h=86, keep_aspect_ratio=True)
    if cm_mn.exists():
        pdf.image(str(cm_mn), x=106, y=y_cm, w=90, h=86, keep_aspect_ratio=True)
    pdf.set_y(y_cm + 90)
    pdf.set_font("Helvetica", "I", 8.8)
    pdf.cell(0, 5, "Figure 4: Held-out PlantVillage confusion matrices - Baseline CNN (left) vs. MobileNetV2 (right).", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.section_h2("8.1 Controlled vs. Field Domain Gap (PlantVillage vs. PlantDoc)")
    pdf.body_p(
        "When trained solely on studio PlantVillage images, MobileNetV2 achieved 90.14% on PlantVillage but only "
        "17.37% (Macro-F1: 0.0734) on PlantDoc field images (n=967), collapsing onto Tomato blight classes due to "
        "natural background clutter and varied lighting. Incorporating PlantDoc training examples into the Colab "
        "T4 training pipeline raised PlantDoc evaluation accuracy to 56.26% (Macro-F1: 0.4207)."
    )

    # =========================================================================
    # PAGE 9: Automated Testing, Runtime & User Interface
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("9. Software Quality, Testing, Runtime & Interface")
    pdf.section_h2("9.1 Automated Test Suite (pytest)")
    pdf.body_p(
        "The test suite under tests/ contains 40 automated unit and integration tests covering image I/O, input "
        "and mask validation, preprocessing, HSV channel ordering, leaf and lesion segmentation, exact severity "
        "boundary cases (0%, 5%, 5.01%, 20%, 20.01%, 40%, 40.1%, 100%), missing-model handling, model caching, "
        "evaluation metrics, duplicate-safe splitting, PDF/JSON reporting, and Streamlit AppTest rendering."
    )

    pdf.section_h2("9.2 End-to-End CPU Runtime Benchmark")
    pdf.add_table(
        ["Metric", "Measured Value", "Notes"],
        [
            ["Images Benchmarked", str(rt_eval.get("num_images", 10)), "Held-out PlantVillage test images (256x256)"],
            ["Hardware Device", str(rt_eval.get("device", "CPU")), "Includes DIP + MobileNetV2 inference; excludes 1x model load"],
            ["Mean Pipeline Runtime", f"{rt_eval.get('mean_ms', 0)} ms", "End-to-end processing per uploaded image"],
            ["Median Pipeline Runtime", f"{rt_eval.get('median_ms', 0)} ms", f"Min: {rt_eval.get('min_ms', 0)} ms | Max: {rt_eval.get('max_ms', 0)} ms"],
        ],
        [48, 40, 98],
    )

    pdf.section_h2("9.3 Interactive Streamlit Interface & Report Export")
    pdf.body_p(
        "The Streamlit application (app.py) provides an upload workflow with metadata cards, sidebar controls "
        "for model selection and advanced DIP parameters, card-based classification and severity summaries with "
        "confidence/severity progress bars, tabbed stage visualizations (Final Annotated Result, Candidate Lesion "
        "& Overlay, Leaf Extraction, HSV Color Analysis, Preprocessing), and unique-filename PDF and JSON downloads."
    )

    # =========================================================================
    # PAGE 10: Limitations, Risk Mitigations & Conclusion
    # =========================================================================
    pdf.add_page()
    pdf.section_h1("10. Known Limitations, Risk Mitigations & Conclusion")
    pdf.add_table(
        ["Risk / Limitation", "Implemented Mitigation in PlantGuard"],
        [
            ["Shadows/glare mistaken for lesions", "Restricted to leaf_mask; labeled candidate symptoms; configurable thresholds"],
            ["Studio-to-field domain gap", "Separate PlantDoc evaluation; optional PlantDoc inclusion in Colab training"],
            ["Duplicate leakage across splits", "SHA-256 + dHash grouping via StratifiedGroupKFold before splitting"],
            ["Failed leaf extraction", "Mask area & contour validation; stops severity and reports 'Unavailable'"],
            ["Missing trained model weights", "Explicit 'Unavailable' status + setup commands; zero fabricated predictions"],
            ["Over-claiming diagnostic authority", "Prominent non-diagnostic and provisional severity disclaimers in UI & PDF"],
        ],
        [62, 124],
    )
    pdf.section_h2("10.1 Conclusion & Current Workspace Status")
    pdf.body_p(
        f"PlantGuard delivers a complete, tested, and explainable plant leaf analysis system combining classical "
        f"DIP and transfer learning. The local dataset configuration has been expanded to {len(class_cfg.get('classes', []))} "
        f"inspected classes (19,833 train / 3,970 val / 3,969 test), while the active deployed weights "
        f"(mobilenetv2.keras v1.1-colab-t4) are ready for immediate inference across the 13 Tomato/Potato classes "
        f"(97.14% PlantVillage accuracy), with PlantGuard_Colab_Training.ipynb prepared to retrain all 20 classes on T4 GPU."
    )

    pdf.ln(2)
    pdf.section_h2("10.2 Source Code Repository")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(20, 83, 45)
    pdf.cell(
        0,
        7,
        "GitHub Repository: https://github.com/Faizanbhattiii/DIP.git",
        link="https://github.com/Faizanbhattiii/DIP.git",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.set_text_color(15, 23, 42)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(output_path))
    return output_path


if __name__ == "__main__":
    out_pdf = PROJECT_ROOT / "docs" / "PlantGuard_Project_Report.pdf"
    build_report(out_pdf)
    print(f"Generated report: {out_pdf}")
