# PlantGuard — Plant Disease Detection, Segmentation and Severity Estimation

**Course:** CEN 444 — Digital Image Processing Laboratory  
**Project Type:** Complex Computing Problem (CCP)

PlantGuard is a modular Python application combining classical Digital Image Processing (DIP) with TensorFlow/Keras leaf classification to analyze **visible leaf symptoms only**.

> **Important Disclaimer:** PlantGuard does not provide a confirmed agricultural diagnosis, does not prescribe pesticides or treatments, and does not measure biological disease severity. Severity percentages and bands reflect visible candidate pixel area only.

---

## Key Features

- **Safe Image Loading & Validation:** Supports JPG/JPEG, PNG, BMP, and TIFF; normalizes grayscale and RGBA images to RGB; rejects corrupt, empty, oversized, or out-of-range inputs; warns on blank/uniform images.
- **Explainable Preprocessing:** Aspect-ratio-preserving resizing with letterbox exclusion mask, Gaussian & Median filtering, and LAB L-channel CLAHE enhancement.
- **HSV Color Analysis:** Explicit RGB-to-HSV conversion, channel statistics, and configurable green/yellow/brown/dark symptom proportions.
- **Leaf Extraction:** Configurable `combined_hsv_otsu`, `hsv_only`, `otsu`, and `kmeans` segmentation with morphological refinement, contour validation, and automatic stop on failed extraction.
- **Candidate Lesion Segmentation:** HSV color thresholding and K-means clustering strictly restricted inside the extracted leaf boundary (`bitwise_and(candidate, leaf_mask)`).
- **Experimental Severity Estimation:** Computes `(Infected Pixels / Total Leaf Pixels) * 100` with exact provisional bands (`0–5% Low`, `>5–20% Moderate`, `>20–40% High`, `>40% Very High`).
- **Disease Classification:** Supports Baseline CNN and MobileNetV2 transfer learning trained on inspected Tomato/Potato splits, with graceful unavailable handling when no model is trained yet.
- **Interactive Streamlit UI & Downloadable Reports:** Exposes intermediate stages and exports unique PDF (with HTML fallback) and JSON reports.

---

## Technology Stack

- **Language:** Python (verified on Python 3.14.3)
- **DIP & Arrays:** OpenCV (`opencv-python`), NumPy, Pillow
- **Data & Visualization:** Pandas, Matplotlib
- **ML & Evaluation:** TensorFlow / Keras (CPU-compatible), scikit-learn
- **UI & Reporting:** Streamlit, fpdf2, PyYAML
- **Testing:** pytest

---

## Project Structure

```text
dip/
├── app.py                          # Streamlit UI entry point
├── config.yaml                     # Centralized configuration
├── requirements.txt                # Project dependencies
├── config/
│   ├── settings.py                 # Config & class-mapping loader/saver
│   └── class_config.json           # Inspected class list (populated by prepare_dataset.py)
├── src/plantguard/
│   ├── image_io.py                 # Safe RGB loading & metadata extraction
│   ├── validation.py               # Input & binary-mask validation
│   ├── preprocessing.py            # Letterbox resize, Gaussian, Median, LAB CLAHE
│   ├── color_analysis.py           # RGB->HSV conversion & color distribution stats
│   ├── leaf_segmentation.py        # Leaf mask extraction & contour validation
│   ├── lesion_segmentation.py      # Leaf-restricted candidate lesion segmentation
│   ├── severity.py                 # Affected-area formula & experimental severity bands
│   ├── classification.py           # Cached Keras inference & missing-model handling
│   ├── visualization.py            # Overlays & annotated stage summaries
│   ├── evaluation.py               # Classification, IoU/Dice, MAE, PSNR/SSIM, runtime
│   ├── report_generator.py         # PDF (+HTML fallback) & JSON report export
│   ├── pipeline.py                 # End-to-end orchestration pipeline
│   └── logging_config.py           # Logging setup
├── training/
│   ├── inspect_dataset.py          # Recursive dataset audit, SHA-256 & dHash checks
│   ├── prepare_dataset.py          # Tomato/Potato filtering & duplicate-safe 70/15/15 split
│   ├── common.py                   # Shared TF dataset, augmentation, and metadata helpers
│   ├── train_cnn.py                # Baseline CNN training script
│   ├── train_mobilenet.py          # MobileNetV2 transfer-learning script
│   ├── evaluate_classifier.py      # Held-out test & PlantDoc evaluation
│   └── compare_models.py           # Side-by-side model comparison table
├── scripts/
│   ├── check_environment.py        # Dependency & TensorFlow device verification
│   ├── create_sample_data.py       # Synthetic demo images (not for training)
│   └── run_pipeline.py             # CLI pipeline runner
├── tests/                          # Automated pytest unit & integration tests
└── docs/                           # Detailed technical documentation
```

---

## Setup & Installation

```powershell
python -m venv .venv --system-site-packages
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/check_environment.py
```

---

## Dataset Setup, Training & Evaluation Workflow

1. **Supply Datasets:** See [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md) for PlantVillage and PlantDoc sources, license verification, and directory placement under `data/raw/plantvillage/` and `data/raw/plantdoc/`.
2. **Inspect Datasets:**
   ```powershell
   python training/inspect_dataset.py
   ```
3. **Select Tomato/Potato Classes & Create Duplicate-Safe Splits:**
   ```powershell
   python training/prepare_dataset.py
   ```
   This updates `config/class_config.json` and writes manifests under `data/splits/`.
4. **Train Models:** See [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md):
   ```powershell
   python training/train_cnn.py
   python training/train_mobilenet.py
   ```
   Trained models are saved to `models/classification/baseline_cnn.keras` and `models/classification/mobilenetv2.keras`, with metadata in `models/metadata/model_metadata.json`.
5. **Evaluate & Compare:**
   ```powershell
   python training/evaluate_classifier.py --model-type baseline_cnn
   python training/evaluate_classifier.py --model-type mobilenetv2
   python training/compare_models.py
   ```

---

## Running Tests & Launching the App

- **Run Automated Tests:**
  ```powershell
  python -m pytest -v
  ```
- **Run CLI Smoke Test on Synthetic Sample:**
  ```powershell
  python scripts/create_sample_data.py
  python scripts/run_pipeline.py data/sample_images/synthetic_symptomatic_leaf.png --report
  ```
- **Launch Streamlit Interface:**
  ```powershell
  streamlit run app.py
  ```
  Use the **Download PDF Report** / **Download JSON Summary** buttons after running analysis. Reports are saved with unique timestamps in `outputs/reports/`.

---

## Known Limitations & Documentation

- [Dataset Guide](docs/DATASET_GUIDE.md)
- [Model Training Guide](docs/MODEL_TRAINING.md)
- [Testing Guide](docs/TESTING.md)
- [Known Limitations](docs/LIMITATIONS.md)
