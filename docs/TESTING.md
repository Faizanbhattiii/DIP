# Testing Guide

## 1. Automated Unit & Integration Tests

Run the full `pytest` suite from the repository root:

```powershell
python -m pytest -v
```

Coverage includes:
- Image loading & validation (`tests/test_image_io.py`, `tests/test_validation.py`)
- Preprocessing & RGB-to-HSV conventions (`tests/test_preprocessing.py`)
- Leaf & leaf-restricted lesion segmentation (`tests/test_leaf_segmentation.py`)
- Exact severity boundary calculations & invalid-mask guards (`tests/test_severity.py`)
- Missing-model handling, class mapping, & model caching (`tests/test_classification.py`)
- Classification, IoU/Dice, MAE, PSNR/SSIM, & runtime benchmarks (`tests/test_evaluation.py`)
- PDF & JSON report generation (`tests/test_report_generator.py`)
- End-to-end pipeline & split leakage prevention + Streamlit smoke test (`tests/test_pipeline.py`, `tests/test_training_and_app.py`)

## 2. Manual & End-to-End Verification

1. Generate synthetic demonstration images:
   ```powershell
   python scripts/create_sample_data.py
   ```
2. Launch Streamlit:
   ```powershell
   streamlit run app.py
   ```
3. Verify workflows:
   - Upload `data/sample_images/synthetic_symptomatic_leaf.png` -> click **Analyze Image** -> inspect all tabs and download PDF + JSON reports.
   - Upload `data/sample_images/synthetic_blank_control.png` -> confirm leaf segmentation fails cleanly and severity reports `Unavailable` (not `0%`).
   - Upload a non-image or corrupt file -> confirm readable error and no stale results from prior uploads.
   - With no trained `.keras` file present -> confirm classification displays `Unavailable` with training instructions while DIP stages run normally.
