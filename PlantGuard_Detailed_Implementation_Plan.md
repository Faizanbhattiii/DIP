# PlantGuard — Detailed Implementation Plan for Google Antigravity

**Project:** PlantGuard — An Intelligent Plant Disease Detection, Segmentation and Severity Estimation System  
**Course:** CEN 444 — Digital Image Processing Laboratory  
**Project type:** Complex Computing Problem (CCP)  
**Primary language:** Python  
**Core technologies:** OpenCV, NumPy, Pandas, Matplotlib, TensorFlow/Keras, Streamlit  
**Dataset sources to investigate:** PlantVillage and PlantDoc  
**Purpose of this document:** A complete, actionable implementation specification for building, testing, and documenting the PlantGuard project.

---

# 1. Instructions to Antigravity

Act as a senior Python developer, computer-vision engineer, machine-learning engineer, and software tester. Build the complete PlantGuard application described in this document.

Do not create only a UI mock-up or a collection of disconnected demonstration scripts. Implement a functioning, modular application in which image upload, preprocessing, leaf extraction, disease classification, lesion segmentation, severity calculation, visualization, evaluation, and report generation are connected.

## 1.1 Mandatory development rules

1. First inspect the existing workspace. If it already contains project files, understand them before changing anything. Preserve useful work and avoid overwriting user data.
2. Create a clear implementation plan/checklist and work through it in stages.
3. Use Python as the primary language and the libraries specified in the proposal.
4. Keep image-processing operations explainable. The application must expose intermediate outputs rather than returning only a disease label.
5. Do not fabricate model predictions, confidence scores, evaluation metrics, dataset statistics, or test results.
6. Do not claim that a model is trained if training has not completed successfully.
7. Do not silently substitute a mock prediction when a model file is missing. Display a clear setup message and provide instructions for training or loading a model.
8. Make the application work with a user-uploaded image without requiring the user to run a separate notebook manually.
9. Keep training, evaluation, image-processing, and interface code separated into modules.
10. Add input validation, useful error messages, logging, and automated tests.
11. Document all commands needed to install dependencies, prepare datasets, train models, run tests, and launch the application.
12. Use reproducible random seeds where applicable and save model configuration and class-label mappings with trained models.
13. Do not download datasets automatically without explaining their source, license/usage terms, size, and destination. Provide clear manual dataset setup instructions if automatic downloading is unreliable.
14. Do not assume every dataset class is in scope. Inspect the available labels first and select compatible tomato and potato classes based on actual dataset contents.
15. Never present the output as a confirmed agricultural diagnosis or pesticide recommendation. PlantGuard analyzes visible image symptoms only.

## 1.2 Required completion behavior

At the end of development:

- Run the automated test suite.
- Run the application and check the main user workflow.
- Run a small end-to-end test with a real image when sample data is available.
- Fix errors found during testing.
- Provide a concise implementation summary, project tree, setup commands, test results, known limitations, and any steps that still require user action.
- Clearly identify whether a trained model and annotation dataset are actually present. If training or annotation work remains, state exactly what is missing.

---

# 2. Project Understanding and Scope

PlantGuard is an image-based plant leaf analysis system. It combines Digital Image Processing (DIP) with machine-learning-based classification.

The application should accept a photograph of a plant leaf and perform the following workflow:

1. Load and validate the uploaded image.
2. Preserve the original image for comparison.
3. Resize and preprocess the image.
4. Apply suitable noise reduction and contrast enhancement.
5. Convert the image into HSV color space for color analysis.
6. Extract the leaf from the background.
7. Classify the leaf into one of the supported trained classes.
8. Identify candidate visibly affected or symptomatic regions within the leaf.
9. Refine the candidate lesion mask using image-processing techniques.
10. Calculate the proportion of the leaf area marked as affected.
11. Assign an experimental severity band.
12. Display intermediate processing results and a final annotated result.
13. Generate a downloadable analysis report.

## 2.1 Scope that must be respected

The initial prototype focuses on selected tomato and potato classes for which compatible dataset examples are available. The final supported classes must be determined after dataset inspection.

PlantVillage is the primary dataset to investigate for initial classification experiments. PlantDoc is a complementary dataset for examining performance under more varied backgrounds. Separately collected photographs may also be used for testing.

The system must analyze visible image symptoms only. It must not:

- Claim to provide a confirmed agricultural diagnosis.
- Prescribe pesticide or chemical treatment.
- Claim that image-based affected area is equivalent to biological disease severity.
- Present the provisional severity bands as universal agricultural standards.
- Treat a high classification confidence as proof that the prediction is correct.

## 2.2 Expected final outcomes

The finished application should provide:

- A working Python prototype for selected plant leaf disease categories.
- Enhanced leaf images.
- Extracted leaf masks.
- Predicted disease categories and model confidence scores.
- Candidate infected-region masks and overlays.
- Estimated affected-area percentage.
- An experimental severity category.
- Classification, segmentation, and severity evaluation results where ground truth is available.
- A simple Streamlit interface.
- A downloadable analysis report.

---

# 3. Recommended Technology Stack

Use the following technologies unless a compatibility issue requires a documented alternative.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV (`opencv-python`) | Image loading, filtering, color conversion, thresholding, morphology, contours |
| NumPy | Image arrays, masks, pixel calculations |
| Pandas | Dataset metadata, prediction logs, evaluation tables |
| Matplotlib | Visualizations, plots, confusion matrix |
| TensorFlow / Keras | CNN training and inference |
| MobileNetV2 | Transfer-learning classification experiment |
| Streamlit | User interface |
| scikit-learn | Data splitting, classification metrics, confusion matrix utilities |
| Pillow | Image format handling and safe conversion |
| pytest | Automated unit and integration tests |

Use compatible, stable package versions and record them in `requirements.txt`. Avoid installing unnecessary libraries.

**Important environment requirement:** Check the installed Python version and TensorFlow compatibility before selecting package versions. If TensorFlow does not support the installed Python version, explain the issue and use a supported Python environment rather than leaving the project in a broken state.

---

# 4. Project Architecture and Folder Structure

Create a modular project. A suggested structure is:

```text
PlantGuard/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── config.yaml
│
├── config/
│   ├── settings.py
│   └── class_config.json
│
├── data/
│   ├── raw/
│   │   ├── plantvillage/
│   │   └── plantdoc/
│   ├── processed/
│   ├── splits/
│   ├── annotations/
│   │   ├── leaf_masks/
│   │   └── lesion_masks/
│   └── sample_images/
│
├── models/
│   ├── classification/
│   ├── checkpoints/
│   └── metadata/
│
├── outputs/
│   ├── reports/
│   ├── predictions/
│   └── evaluation/
│
├── src/
│   └── plantguard/
│       ├── __init__.py
│       ├── image_io.py
│       ├── validation.py
│       ├── preprocessing.py
│       ├── color_analysis.py
│       ├── leaf_segmentation.py
│       ├── lesion_segmentation.py
│       ├── classification.py
│       ├── severity.py
│       ├── visualization.py
│       ├── evaluation.py
│       ├── report_generator.py
│       ├── pipeline.py
│       └── logging_config.py
│
├── training/
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── train_cnn.py
│   ├── train_mobilenet.py
│   ├── evaluate_classifier.py
│   └── compare_models.py
│
├── scripts/
│   ├── check_environment.py
│   ├── create_sample_data.py
│   └── run_pipeline.py
│
├── tests/
│   ├── conftest.py
│   ├── test_image_io.py
│   ├── test_validation.py
│   ├── test_preprocessing.py
│   ├── test_leaf_segmentation.py
│   ├── test_lesion_segmentation.py
│   ├── test_severity.py
│   ├── test_classification.py
│   ├── test_evaluation.py
│   ├── test_report_generator.py
│   └── test_pipeline.py
│
└── docs/
    ├── DATASET_GUIDE.md
    ├── MODEL_TRAINING.md
    ├── TESTING.md
    └── LIMITATIONS.md
```

The exact structure can be adjusted if needed, but maintain separation between the Streamlit interface, core processing modules, training scripts, data, models, tests, and documentation.

Do not commit large datasets, generated model weights, uploaded user photographs, or private outputs to source control. Add appropriate entries to `.gitignore`.

---

# 5. Phase 1 — Environment Setup and Project Foundation

## 5.1 Inspect the development environment

Before coding:

1. Identify the operating system and Python version.
2. Check whether `pip` is available.
3. Check whether the selected TensorFlow version supports the Python version.
4. Check available disk space because image datasets and trained models may be large.
5. Check whether the workspace already has a virtual environment.
6. Check whether Git is initialized.

Create and use a virtual environment.

Example Windows commands:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install dependencies from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

Create a dependency list containing only packages the project actually uses. Pin versions after confirming compatibility.

## 5.2 Environment verification script

Create `scripts/check_environment.py`.

It should:

- Print the Python version.
- Check imports for OpenCV, NumPy, Pandas, Matplotlib, TensorFlow, and Streamlit.
- Print installed versions.
- Check whether TensorFlow can detect a CPU and, if applicable, a GPU.
- Print a readable pass/fail status for each dependency.
- Exit with a nonzero status if a mandatory dependency is missing.

GPU support must be optional. The application should remain usable on a CPU, although training may take longer.

## 5.3 Configuration

Use a central configuration file rather than scattering settings throughout the code.

Include configurable values for:

- Image input dimensions.
- Supported plant types and selected class labels.
- Training batch size and number of epochs.
- Random seed.
- Dataset paths.
- Model paths.
- Confidence display precision.
- Segmentation parameters.
- Morphological kernel size.
- Severity-band boundaries.
- Maximum upload size and supported file types.
- Report output location.

Do not hardcode a disease-class list until dataset inspection confirms the exact labels.

**Deliverable:** A working Python environment, verified dependencies, initial folder structure, and documented setup instructions.

---

# 6. Phase 2 — Dataset Inspection and Preparation

This phase is important because model quality depends on dataset quality and compatible labels.

## 6.1 Dataset sources

Investigate:

- PlantVillage repository: https://github.com/spMohanty/PlantVillage-Dataset
- PlantDoc repository: https://github.com/pratikkayal/PlantDoc-Dataset

Before using either dataset:

1. Review its repository structure.
2. Identify the actual image files and class-folder names.
3. Review available license and usage terms.
4. Check whether the images can legally be used for this academic project.
5. Record the source and any relevant attribution requirements.
6. Inspect image quality, class balance, and label consistency.

Do not assume that both datasets have identical class names or label definitions.

## 6.2 Dataset inspection script

Create `training/inspect_dataset.py`.

The script should:

- Scan the selected dataset directories recursively.
- Identify image files using supported extensions.
- Read image dimensions and verify that files can be decoded.
- Extract labels from the actual directory structure or an explicit metadata file.
- Count images per class.
- Identify unreadable images.
- Identify duplicate files using file hashes.
- Where feasible, identify likely near-duplicates using perceptual hashes or image similarity.
- Save a dataset summary CSV.
- Generate a class-distribution plot.
- Print a readable summary.

Suggested CSV fields:

```text
image_path, dataset_source, class_label, width, height, file_size, readable, file_hash
```

Do not silently delete problematic files. Report them and provide a documented cleaning step.

## 6.3 Select the final class subset

Select compatible tomato and potato classes only after inspecting actual data.

The class-selection process should:

1. Identify healthy and disease categories available for tomato and potato.
2. Check the number of examples in each category.
3. Check whether labels have compatible meanings across data sources.
4. Avoid combining labels that represent different concepts.
5. Exclude classes with insufficient or unreliable examples, documenting the reason.
6. Save the final class list to `config/class_config.json`.

The final list must be used consistently by training, validation, inference, and reporting.

## 6.4 Train, validation, and test split

Create a reproducible split. A reasonable starting target is:

- Training: 70%
- Validation: 15%
- Test: 15%

These percentages are a starting configuration and may be adjusted if dataset size or class counts require it.

Mandatory split rules:

- Use stratification where possible.
- Keep class distributions reasonably balanced across splits.
- Do not allow duplicate or near-duplicate images to leak across splits.
- Keep the test set separate from model selection and tuning.
- Save the split manifest to CSV so the same split can be reproduced.
- Set and record a random seed.
- If images from the same original source or capture session are related, group them before splitting where possible.

For example:

```text
image_path,class_label,split,dataset_source,group_id
```

## 6.5 Image preprocessing for training

For classification:

- Convert all images to a consistent color order.
- Resize to the model input dimensions.
- Use the preprocessing function appropriate to the selected model.
- Ensure label-to-index mappings are saved.
- Apply augmentation only to the training data.

Potential augmentation:

- Horizontal flip where appropriate.
- Small rotations.
- Small zoom or translation.
- Moderate brightness/contrast changes.
- Limited variation in image orientation.

Do not apply aggressive augmentation that changes disease appearance or creates unrealistic samples. Validation and test images must not receive random training augmentation.

## 6.6 PlantDoc and varied-background evaluation

Use PlantDoc and separately collected photographs to examine robustness under more varied backgrounds.

Do not automatically merge PlantDoc into PlantVillage training. First verify label compatibility and inspect possible domain differences.

A useful experiment is:

- Train on a selected PlantVillage subset.
- Evaluate on the held-out PlantVillage test set.
- Separately evaluate on compatible PlantDoc examples.
- Report the two results separately.

This makes it possible to discuss the difference between controlled and more varied image conditions.

**Deliverables:**

- Dataset inspection report.
- Selected class list.
- Cleaned dataset index.
- Reproducible split manifests.
- Class-distribution chart.
- Documentation of dataset sources, labels, limitations, and usage terms.

---

# 7. Phase 3 — Image Loading and Validation

Implement `src/plantguard/image_io.py` and `validation.py`.

## 7.1 Supported image formats

Support common formats such as:

- JPG / JPEG
- PNG
- BMP
- TIFF, if supported reliably by the selected image-loading method

The application must reject unsupported or unreadable files with a clear message.

## 7.2 Image-loading requirements

- Load an uploaded file safely.
- Convert it into a consistent RGB representation for the application pipeline.
- Keep a copy of the original image.
- Preserve the original dimensions and filename for the report.
- Handle grayscale images by converting them to a three-channel representation when appropriate.
- Handle images with an alpha channel by converting them safely to RGB.
- Avoid assuming that OpenCV and Pillow use the same channel order.
- Avoid modifying the original uploaded file.

## 7.3 Input validation

Check:

- The file is present.
- The file extension and decoded content are supported.
- The image is not empty.
- Width and height are valid.
- The image is not excessively large.
- The decoded array has a valid shape and data type.
- The image can be processed without raising an unhandled exception.

For a blank or almost entirely uniform image, warn the user that meaningful leaf analysis may not be possible.

**Deliverable:** A reliable image-loading and validation module.

---

# 8. Phase 4 — Digital Image Preprocessing

Implement `src/plantguard/preprocessing.py`.

The aim is to improve image consistency while preserving visible disease features.

## 8.1 Resizing

- Resize the image to a consistent working size for processing.
- Preserve aspect ratio where practical.
- If padding is used, document how the padding is excluded from subsequent pixel calculations.
- Keep the original image dimensions for display and report metadata.
- Use a separate model-specific resizing step for classification if the model input dimensions differ from the DIP working size.

Avoid distorting the leaf by stretching an image to an unrelated aspect ratio.

## 8.2 Noise reduction

Implement both:

- Gaussian filtering.
- Median filtering.

Provide configurable kernel sizes and compare the results.

Use Gaussian filtering for suitable smooth noise reduction. Use median filtering where impulse-like noise is present.

Do not force filtering if it removes small lesions or important leaf details. Keep the original and filtered images available for comparison.

## 8.3 CLAHE contrast enhancement

Implement Contrast Limited Adaptive Histogram Equalization (CLAHE).

Requirements:

- Apply CLAHE to a suitable luminance or lightness channel rather than independently altering every RGB channel without justification.
- Convert to a suitable color representation, apply CLAHE, and convert back.
- Make clip limit and tile-grid size configurable.
- Display the enhanced result beside the original.
- Avoid excessive enhancement that creates misleading colors or amplifies noise.

## 8.4 Preprocessing outputs

Return a structured result containing:

- Original image.
- Resized image.
- Gaussian-filtered image.
- Median-filtered image.
- CLAHE-enhanced image.
- Selected image for subsequent segmentation.
- Processing metadata.

Allow the pipeline to choose a documented default preprocessing path. Do not make the user manually select every intermediate step to get a result.

**Deliverable:** A preprocessing module with visual comparisons and unit tests.

---

# 9. Phase 5 — RGB/BGR to HSV Color Analysis

Implement `src/plantguard/color_analysis.py`.

## 9.1 Color conversion

- Ensure the input channel order is known.
- Convert the working image to HSV using OpenCV.
- Make the HSV image available for visualization and segmentation.
- Explain the roles of hue, saturation, and value in the interface or documentation.

## 9.2 Color analysis

Analyze HSV distributions inside the candidate leaf region where possible.

Potential uses:

- Green leaf-region detection.
- Candidate yellow/brown discoloration detection.
- Candidate dark or necrotic regions.
- Color-based thresholding experiments.

Do not treat a single fixed HSV range as universally valid for all lighting conditions or plant types.

## 9.3 Parameter handling

- Keep HSV threshold values configurable.
- Document the selected thresholds and their intended use.
- Allow tuning through configuration or a controlled advanced-settings section.
- Keep a distinction between the leaf mask and the lesion mask.

**Deliverable:** HSV conversion and color-analysis module.

---

# 10. Phase 6 — Leaf Segmentation

Implement `src/plantguard/leaf_segmentation.py`.

The goal is to isolate the leaf from the image background and create a binary leaf mask.

## 10.1 Candidate approaches

Implement a baseline approach using one or more of:

- Color thresholding in HSV.
- Thresholding in another suitable color space.
- Otsu thresholding where appropriate.
- K-means clustering as an experimental alternative.

The algorithm should not assume that every leaf is bright green or that every background has one color.

## 10.2 Mask creation

Create a binary mask with a consistent convention:

- Leaf pixels = 255.
- Background pixels = 0.

Ensure the mask dimensions match the working image.

## 10.3 Morphological refinement

Use OpenCV morphological operations:

- Erosion.
- Dilation.
- Opening.
- Closing.

Purpose:

- Remove small isolated noise.
- Reduce unwanted gaps.
- Smooth irregular boundaries where appropriate.
- Improve connected leaf regions.

Use a configurable structuring element and kernel size. Avoid excessive erosion or dilation because it can change the measured leaf area.

## 10.4 Contour analysis

Use contour detection to:

- Identify connected candidate regions.
- Remove clearly irrelevant small components when justified.
- Find the primary leaf contour when the image contains one leaf.
- Calculate contour area and bounding rectangle.
- Draw the detected boundary for visualization.

Do not blindly keep the largest contour if multiple leaves may be present. If the image contains multiple leaves and the implementation cannot reliably separate them, warn the user or define a documented single-leaf input requirement.

## 10.5 Leaf-mask validation

Check:

- The mask is binary.
- The mask is not empty.
- The mask contains a plausible number of pixels.
- The mask is aligned with the source image.
- The mask does not cover nearly the entire image when that indicates a failed segmentation.
- The selected contour is plausible.

If segmentation fails, stop severity calculation and show a clear warning rather than producing a misleading percentage.

## 10.6 Leaf segmentation outputs

Return:

- Leaf binary mask.
- Image with background removed.
- Image with leaf contour.
- Leaf pixel count.
- Bounding rectangle.
- Segmentation status and warnings.
- Parameters used.

**Deliverable:** Leaf extraction module and visual results.

---

# 11. Phase 7 — Disease Classification

Implement model training in `training/` and inference in `src/plantguard/classification.py`.

The proposal requires a baseline CNN and investigation of MobileNetV2 transfer learning.

## 11.1 Baseline CNN

Build a baseline CNN using TensorFlow/Keras.

Suggested architecture:

1. Input layer.
2. Convolution block with ReLU.
3. Max-pooling.
4. Additional convolution and pooling blocks.
5. Flatten or global pooling.
6. Dense layer.
7. Dropout for regularization.
8. Output layer with one unit per selected class and softmax activation.

The exact number of layers and filters can be chosen experimentally. Keep the model reasonably sized for the available hardware.

Compile with:

- Suitable optimizer such as Adam.
- Sparse categorical cross-entropy if integer labels are used, or categorical cross-entropy if one-hot labels are used.
- Accuracy as a basic training metric.

Save training history and model checkpoints.

## 11.2 MobileNetV2 transfer learning

Implement a separate MobileNetV2 experiment.

Requirements:

- Load MobileNetV2 with ImageNet weights when available.
- Exclude the original top classification layer.
- Add a project-specific classification head.
- Freeze the pretrained base during the initial training stage.
- Train the new classification head.
- Optionally fine-tune selected upper layers in a later stage.
- Use the MobileNetV2-specific preprocessing function.
- Avoid applying an incompatible normalization pipeline.
- Save the final model and class mapping.

If pretrained weights cannot be downloaded, report the issue and provide a documented alternative. Do not pretend pretrained weights were loaded.

## 11.3 Training safeguards

- Use the fixed training/validation/test split.
- Do not train on the test set.
- Use early stopping where appropriate.
- Save the best model based on validation performance.
- Save training and validation loss/accuracy history.
- Use class weighting if class imbalance justifies it.
- Record the model configuration and random seed.
- Detect and report class imbalance.
- Check for overfitting by comparing training and validation curves.

## 11.4 Model comparison

Compare the baseline CNN and MobileNetV2 on the same held-out test split.

Report:

- Test accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class metrics.
- Training duration.
- Inference duration where measured.

Do not choose a model based only on training accuracy.

## 11.5 Classification inference

The inference function should:

1. Receive an RGB image.
2. Apply the exact resizing and preprocessing expected by the selected model.
3. Load the trained model once where practical, not on every Streamlit rerun.
4. Run prediction.
5. Convert model outputs to class scores.
6. Map the predicted index to the saved class label.
7. Return the predicted label and confidence score.
8. Return the ranked class scores if useful.
9. Handle missing or invalid model files clearly.

The interface must call the output a model prediction or model confidence score, not a confirmed diagnosis.

## 11.6 Confidence and unsupported inputs

If the prediction confidence is low, show a caution message. A softmax score is not necessarily a calibrated probability.

If the input appears unrelated to the supported plant classes, the model may still output one of its known classes. Where possible, add a documented out-of-scope warning based on available validation evidence. Do not claim reliable unknown-class detection unless it has been implemented and tested.

**Deliverables:**

- Baseline CNN training script.
- MobileNetV2 training script.
- Saved trained model(s), if training succeeds.
- Saved class-label mapping.
- Training history plots.
- Model comparison and test evaluation.

---

# 12. Phase 8 — Lesion / Candidate Symptomatic-Region Segmentation

Implement `src/plantguard/lesion_segmentation.py`.

The objective is to identify candidate visibly affected regions inside the extracted leaf.

This is a separate task from disease classification. A predicted disease class does not automatically provide a pixel-level lesion mask.

## 12.1 Segmentation approach

Start with explainable color-based methods:

- Convert the image to HSV.
- Restrict candidate lesion detection to pixels inside the leaf mask.
- Identify candidate yellow, brown, dark, or otherwise selected symptom colors using configurable thresholds.
- Optionally use K-means clustering to group colors within the leaf.
- Compare candidate masks from thresholding and clustering.

The chosen method should be documented and its limitations made visible.

## 12.2 Important segmentation rule

The lesion mask must never include background pixels.

Apply the leaf mask to the candidate lesion mask:

```python
lesion_mask = cv2.bitwise_and(candidate_lesion_mask, leaf_mask)
```

Use a consistent binary-mask convention:

- Candidate affected pixels = 255.
- Other pixels = 0.

## 12.3 Morphological refinement

Use suitable operations to refine the lesion mask:

- Opening to remove small isolated noise.
- Closing to fill small gaps.
- Erosion or dilation only where needed.
- Connected-component or contour filtering where justified.

Avoid removing genuine small lesions merely because they are small.

## 12.4 Segmentation alternatives and limitations

Color-based segmentation can confuse disease symptoms with:

- Shadows.
- Natural aging.
- Yellowing caused by other factors.
- Reflections and glare.
- Soil or background pixels that were mistakenly included in the leaf mask.
- Normal color variation.

Therefore:

- Label the output as candidate symptomatic or affected regions.
- Do not describe every selected pixel as confirmed infection.
- Keep segmentation parameters configurable.
- Compare segmentation methods on annotated images.
- Record failure cases.

## 12.5 Manual annotation set

Prepare a small manually annotated set of leaf masks and lesion masks for evaluation.

Requirements:

- Store annotation files in a documented format.
- Ensure each mask is aligned with its original image.
- Use consistent binary-mask conventions.
- Record annotation provenance and annotator guidance.
- Keep leaf and lesion masks separate.
- Ensure lesion annotations are restricted to the leaf.
- Split annotation examples appropriately if they are used for tuning and final evaluation.

A class label alone is not pixel-level ground truth. Do not calculate IoU or Dice against a disease class label.

**Deliverables:** Candidate lesion masks, segmentation overlays, selected parameters, and an annotated evaluation subset.

---

# 13. Phase 9 — Severity Estimation

Implement `src/plantguard/severity.py`.

## 13.1 Required formula

Calculate affected-area percentage using:

\[
\text{Affected Area (\%)} =
\frac{\text{Infected Pixels}}{\text{Total Leaf Pixels}} \times 100
\]

Where:

- Infected Pixels = number of nonzero pixels in the lesion mask that also belong to the leaf mask.
- Total Leaf Pixels = number of nonzero pixels in the leaf mask.

Use the intersection of the two masks when counting affected pixels so that background pixels cannot inflate the result.

## 13.2 Calculation requirements

1. Confirm that the leaf and lesion masks have matching dimensions.
2. Confirm that masks are valid and nonempty.
3. Restrict lesion pixels to the leaf mask.
4. Count leaf pixels.
5. Count affected pixels.
6. Calculate the percentage.
7. Clamp only for numerical safety; do not hide an invalid mask or invalid calculation.
8. Return counts and percentage, not only the severity label.

Example:

- Total leaf pixels: 100,000.
- Candidate affected pixels: 18,500.
- Affected area: 18.5%.

## 13.3 Experimental severity bands

Use the proposal's provisional project-defined bands:

| Affected leaf area | Experimental category |
|---:|---|
| 0%–5% | Low |
| Above 5%–20% | Moderate |
| Above 20%–40% | High |
| Above 40% | Very High |

Boundary handling must be exact:

- 5.00% belongs to Low.
- A value greater than 5.00% and up to 20.00% belongs to Moderate.
- A value greater than 20.00% and up to 40.00% belongs to High.
- A value greater than 40.00% belongs to Very High.

These are provisional experimental categories, not universal agricultural standards. Display that qualification in the interface and report.

## 13.4 Invalid or failed segmentation

If the leaf mask is empty, do not divide by zero. Return an unavailable result and a clear warning.

If lesion segmentation fails or returns an invalid mask, do not report 0% as though the leaf were healthy. Distinguish:

- Valid segmentation with zero candidate affected pixels.
- Failed segmentation.
- Unavailable severity estimate.

## 13.5 Severity validation

For annotated examples, calculate a reference affected-area percentage from the annotated masks and compare it with the predicted estimate.

Use Mean Absolute Error:

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}
|\text{estimated severity}_i-\text{reference severity}_i|
\]

Express both estimated and reference severity in percentage points.

**Deliverable:** A tested severity calculation module with pixel counts, percentage, experimental band, and warnings.

---

# 14. Phase 10 — Visualization and Explainability

Implement `src/plantguard/visualization.py`.

The application must show the processing stages rather than hiding them.

## 14.1 Required visual outputs

Display:

1. Original uploaded image.
2. Resized image.
3. Selected preprocessed image.
4. CLAHE-enhanced image.
5. HSV or selected color-analysis visualization.
6. Leaf binary mask.
7. Background-removed leaf.
8. Leaf boundary / contour visualization.
9. Candidate lesion binary mask.
10. Final lesion overlay on the original or working image.
11. Final annotated result.

Use readable titles and labels. Make sure the displayed masks are not accidentally converted into misleading color images.

## 14.2 Overlay design

Create an overlay that:

- Preserves the original leaf appearance.
- Highlights candidate affected regions in a distinct visible color.
- Draws the leaf boundary if useful.
- Includes a legend explaining what the overlay represents.
- Does not imply that the highlighted pixels are confirmed infection.

## 14.3 Numeric result display

Show:

- Predicted class.
- Model confidence score.
- Total leaf pixel count.
- Candidate affected pixel count.
- Estimated affected-area percentage.
- Experimental severity category.
- Processing time, where measured.
- Warnings or limitations.

**Deliverable:** Clear intermediate images and a final explainable result.

---

# 15. Phase 11 — Streamlit User Interface

Implement `app.py` as the application entry point. Keep processing logic in `src/plantguard/`.

## 15.1 Interface layout

Create a clean, professional interface with the title:

**PlantGuard — Plant Disease Detection and Severity Estimation**

Suggested sections:

### A. Home / Introduction

- Brief project description.
- Supported plant types and disease classes loaded from model metadata.
- Explanation that the tool analyzes visible symptoms only.
- Instructions for uploading a clear leaf image.

### B. Image Upload

- Streamlit file uploader.
- Supported file-format guidance.
- Display uploaded filename and original image.
- Validate the image before processing.
- Provide a clear error for unsupported or corrupt images.

### C. Analysis Controls

- Main **Analyze Image** button.
- Optional advanced settings for preprocessing or segmentation parameters.
- Do not expose dozens of confusing controls by default.
- Use safe default parameters.

### D. Processing Results

Show the DIP outputs in a logical sequence:

- Preprocessing.
- HSV analysis.
- Leaf extraction.
- Lesion segmentation.
- Overlay.

Use tabs, expanders, or columns to keep the page readable.

### E. Classification Results

Show:

- Predicted class.
- Confidence score.
- Optional ranked class scores.
- Caution message where confidence is low.
- Model name/version if available.

### F. Severity Results

Show:

- Estimated affected-area percentage.
- Experimental severity band.
- Total leaf pixels.
- Candidate affected pixels.
- Explanation of the formula.
- Qualification that the value measures visible image area and is not biological disease severity.

### G. Download Report

Provide a button to download the analysis report.

### H. About / Limitations

Explain:

- Dataset sources.
- Supported classes.
- Model limitations.
- Segmentation limitations.
- Experimental severity bands.
- No confirmed diagnosis or treatment recommendation.

## 15.2 User experience requirements

- Keep the interface responsive and readable.
- Use meaningful headings and status messages.
- Show a spinner or progress indicator during longer operations.
- Do not crash on invalid uploads.
- Do not retrain the model on every app rerun.
- Cache model loading and other safe reusable resources.
- Cache processing results only when cache keys correctly account for image and parameter changes.
- Keep session state predictable.
- Do not show stale results after a new image is uploaded.
- Provide a clear way to analyze another image.

## 15.3 Missing-model behavior

If the model has not been trained or the model file is missing:

- Do not generate a fake prediction.
- Display a clear message that classification is unavailable.
- Show the exact training command or setup instruction.
- Allow independent DIP stages to run if the application is designed to support them safely.
- Mark the final classification field as unavailable.

**Deliverable:** A functioning Streamlit interface connected to the actual pipeline.

---

# 16. Phase 12 — End-to-End Analysis Pipeline

Implement `src/plantguard/pipeline.py`.

Create one main function that coordinates the stages.

Suggested conceptual flow:

```text
Uploaded image
      |
      v
Image loading and validation
      |
      v
Preprocessing
      |
      +----------------------+
      |                      |
      v                      v
HSV/color analysis      Classification
      |                      |
      v                      |
Leaf segmentation            |
      |                      |
      v                      |
Lesion candidate segmentation|
      |                      |
      v                      |
Severity estimation          |
      |                      |
      +----------+-----------+
                 |
                 v
          Result assembly
                 |
                 v
      Visualization and report
```

The pipeline should return a structured result object or dictionary with clearly named fields, such as:

```python
{
    "status": "success",
    "image_metadata": {},
    "preprocessing": {},
    "leaf_segmentation": {},
    "classification": {},
    "lesion_segmentation": {},
    "severity": {},
    "visualizations": {},
    "warnings": [],
    "timings": {}
}
```

Use actual arrays and measured values in the internal result. Do not put large image arrays into JSON reports directly.

## 16.1 Pipeline behavior

- Validate before processing.
- Run stages in a defined order.
- Check each stage's output before passing it to the next.
- Handle optional classification availability separately from DIP availability.
- Stop severity calculation if the leaf mask is invalid.
- Record warnings instead of hiding uncertainty.
- Measure processing time for each major stage.
- Return a consistent result structure for success and failure cases.

**Deliverable:** One reliable end-to-end pipeline used by Streamlit and command-line testing.

---

# 17. Phase 13 — Report Generation

Implement `src/plantguard/report_generator.py`.

Generate a downloadable report for each successful analysis.

A PDF report is recommended, but a CSV/JSON result export can also be provided.

## 17.1 Report contents

Include:

1. Project name: PlantGuard.
2. Analysis date and time.
3. Uploaded image filename.
4. Image dimensions.
5. Predicted disease class, if classification is available.
6. Model confidence score, if available.
7. Model name/version.
8. Total leaf pixel count.
9. Candidate affected pixel count.
10. Estimated affected-area percentage.
11. Experimental severity category.
12. Brief explanation of the affected-area formula.
13. Original image.
14. Leaf mask or leaf extraction result.
15. Candidate lesion mask.
16. Final overlay.
17. Processing warnings.
18. Important limitations and disclaimer.

## 17.2 Report accuracy rules

- Do not include values that were not calculated.
- If a stage failed, report that it was unavailable and include the reason.
- Do not describe candidate lesion pixels as confirmed infection.
- Include the provisional nature of severity bands.
- Do not include a treatment recommendation.
- Use a unique output filename to avoid overwriting earlier reports.

## 17.3 Export formats

At minimum, provide a downloadable PDF report. If PDF generation becomes a significant dependency issue, provide a well-structured HTML report or another documented format as a fallback, but do not silently omit report generation.

Also consider a JSON export for machine-readable analysis results. Convert numeric values to standard serializable types and exclude raw image arrays.

**Deliverable:** A report that accurately reflects the actual analysis result.

---

# 18. Phase 14 — Evaluation and Experimental Results

Implement `src/plantguard/evaluation.py` and training evaluation scripts.

Evaluation must be performed separately for classification, segmentation, severity estimation, enhancement, and runtime.

## 18.1 Classification evaluation

Use the held-out test set.

Calculate:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class precision, recall, and F1-score.

For multiclass classification, state the averaging method used for precision, recall, and F1-score (for example, macro and weighted).

Save:

- A CSV containing per-class metrics.
- A confusion-matrix image.
- A classification report.
- A summary of the test split and model configuration.

Do not use validation performance as the final test result.

## 18.2 Segmentation evaluation

Compare predicted leaf and lesion masks with manually annotated reference masks.

Calculate:

\[
IoU = \frac{|A \cap B|}{|A \cup B|}
\]

\[
Dice = \frac{2|A \cap B|}{|A|+|B|}
\]

Handle empty-mask cases explicitly and document the chosen convention.

Report leaf-mask and lesion-mask metrics separately. Do not combine them into one unexplained score.

## 18.3 Severity evaluation

For each annotated image:

1. Calculate reference affected-area percentage from the reference leaf and lesion masks.
2. Calculate predicted affected-area percentage from the predicted masks.
3. Compare the two values.
4. Calculate MAE in percentage points.
5. Save per-image errors and the overall MAE.

## 18.4 Enhancement evaluation

Where a suitable reference image exists, evaluate PSNR and SSIM.

Where no appropriate reference exists, use visual inspection and document why PSNR/SSIM are not meaningful for that case.

Do not claim that a higher PSNR or SSIM always means disease analysis has improved.

## 18.5 Runtime evaluation

Measure average processing time per image.

Record:

- Image dimensions.
- Hardware/environment where known.
- Whether model loading is included.
- Whether the timing is CPU or GPU.
- Number of test images.
- Average and, if practical, median runtime.

Separate model-loading time from per-image inference time where possible.

## 18.6 Robustness experiments

Test images with different conditions:

- Bright and dim illumination.
- Different backgrounds.
- Shadows.
- Mild blur.
- Different image resolutions.
- Leaves with different orientations.
- Healthy and visibly symptomatic leaves.
- Images with more than one leaf, if multi-leaf support is claimed.

Record failure cases rather than excluding them from discussion.

**Deliverable:** Reproducible evaluation outputs and a written discussion of model and segmentation limitations.

---

# 19. Phase 15 — Testing Strategy

Testing is mandatory. Build automated tests with `pytest` and perform manual application tests.

Tests must not depend on a real dataset or trained model unless they are explicitly marked as integration tests. Use small synthetic images and temporary files for unit tests.

## 19.1 Unit tests

### A. Image loading and validation

Test:

1. Valid JPEG loads successfully.
2. Valid PNG loads successfully.
3. Grayscale image is handled correctly.
4. RGBA image is converted safely.
5. Corrupt image is rejected with a readable error.
6. Empty file is rejected.
7. Unsupported file format is rejected.
8. Oversized image is rejected or handled according to configured limits.
9. Image dimensions and metadata are reported correctly.
10. Channel order is consistent.

Expected result: Valid images are loaded into the documented representation, and invalid images fail gracefully.

### B. Preprocessing

Test:

1. Resizing returns the expected dimensions.
2. Aspect ratio is preserved if that is the selected policy.
3. Gaussian filtering returns a valid image.
4. Median filtering returns a valid image.
5. CLAHE returns an image of the expected dimensions and channel structure.
6. Processing does not modify the original image array unexpectedly.
7. Output values remain within valid image ranges.
8. Very small images do not cause unhandled OpenCV errors.

Expected result: All preprocessing operations return valid images and preserve required metadata.

### C. HSV conversion

Test:

1. RGB-to-HSV conversion returns the expected shape.
2. Output is not accidentally treated as BGR.
3. A known synthetic color is converted consistently.
4. Invalid input shape is rejected.
5. HSV thresholding returns a binary mask.

Expected result: Color conversion and thresholding use consistent channel conventions.

### D. Leaf segmentation

Test:

1. A synthetic leaf-like foreground against a plain background produces a nonempty mask.
2. The mask dimensions match the input image.
3. The mask contains only 0 and 255.
4. Morphological refinement returns a valid mask.
5. Contour detection handles no-contour input.
6. A blank image is reported as segmentation failure.
7. The algorithm does not return an empty mask as a successful leaf extraction.
8. A multi-component image follows the documented selection behavior.

Expected result: Valid foreground regions are returned and segmentation failure is clearly identified.

### E. Lesion segmentation

Test:

1. Lesion mask dimensions match the leaf mask.
2. Lesion mask is binary.
3. Lesion mask contains no pixels outside the leaf mask.
4. A synthetic brown region inside a synthetic leaf can be detected under configured test thresholds.
5. A candidate region outside the leaf is excluded.
6. Morphological operations do not change mask dimensions.
7. Empty candidate masks are handled correctly.
8. Invalid or mismatched masks produce a clear error.

Expected result: Candidate lesion pixels are always restricted to the valid leaf region.

### F. Severity calculation

Use exact synthetic masks with known pixel counts.

Test cases:

| Test case | Leaf pixels | Affected pixels | Expected percentage | Expected band |
|---|---:|---:|---:|---|
| No candidate affected pixels | 1000 | 0 | 0% | Low |
| Exact lower boundary | 1000 | 50 | 5% | Low |
| Just above 5% | 10000 | 501 | 5.01% | Moderate |
| Exact 20% | 1000 | 200 | 20% | Moderate |
| Just above 20% | 10000 | 2001 | 20.01% | High |
| Exact 40% | 1000 | 400 | 40% | High |
| Above 40% | 1000 | 401 | 40.1% | Very High |
| All leaf pixels affected | 1000 | 1000 | 100% | Very High |

Also test:

- Empty leaf mask.
- Mismatched mask dimensions.
- Lesion pixels outside the leaf.
- Non-binary mask inputs if the function is intended to normalize them.
- Zero denominator.
- Invalid data types.

Expected result: Percentages and boundary categories match the formula and proposal exactly. Invalid segmentation must not be presented as 0% disease.

### G. Classification

Test:

1. Missing model file produces an explicit unavailable status.
2. Missing class mapping is reported.
3. Valid image is resized and preprocessed correctly.
4. Output index maps to the correct class label.
5. Confidence is within the expected numeric range.
6. Invalid model output is handled.
7. Class-score count matches the saved class mapping.
8. Model is not loaded repeatedly on every ordinary inference call where caching is intended.

Expected result: Inference uses the real trained model and saved mapping, or clearly reports why it cannot run.

### H. Evaluation metrics

Test:

1. Classification metrics match a small known example.
2. Confusion matrix dimensions match the number of classes.
3. IoU is correct for known masks.
4. Dice is correct for known masks.
5. Empty-mask behavior is documented and consistent.
6. Severity MAE matches a small known example.
7. Invalid inputs are rejected.

Expected result: Evaluation functions produce mathematically correct values.

### I. Report generation

Test:

1. A report is generated from a valid result object.
2. The report contains the project name.
3. The report includes calculated values.
4. Failed stages are identified as unavailable.
5. Warnings and limitations are included.
6. Output filenames do not overwrite earlier reports.
7. JSON export is serializable if provided.
8. Report generation handles optional classification results.

Expected result: Reports contain only actual result data and can be opened successfully.

## 19.2 Integration tests

Test the modules working together:

1. Load a valid image and run preprocessing.
2. Run preprocessing followed by leaf segmentation.
3. Run leaf segmentation followed by lesion segmentation.
4. Run both masks through severity calculation.
5. Run classification when a trained model is available.
6. Assemble a complete result object.
7. Generate visualizations from the result object.
8. Generate a report from the result object.
9. Verify that a failed leaf segmentation prevents severity calculation.
10. Verify that missing classification weights do not crash otherwise available DIP stages.

Expected result: Modules exchange compatible image shapes, color formats, masks, and result fields.

## 19.3 End-to-end tests

Perform the following complete workflows:

### Workflow 1 — Normal successful analysis

- Launch Streamlit.
- Upload a supported leaf image.
- Click Analyze Image.
- Verify that the original image appears.
- Verify preprocessing outputs.
- Verify HSV analysis.
- Verify leaf mask and extracted leaf.
- Verify predicted class if a model exists.
- Verify lesion mask and overlay.
- Verify affected-area calculation.
- Verify experimental severity band.
- Download the report.
- Open the report and check its contents.

### Workflow 2 — Invalid upload

- Upload a corrupt or unsupported file.
- Verify that a readable error is shown.
- Verify that the application remains usable.
- Verify that no stale previous result is displayed as the new result.

### Workflow 3 — Missing model

- Temporarily configure a nonexistent model path.
- Upload a valid image.
- Verify that classification is marked unavailable.
- Verify that no fake disease class or confidence is shown.
- Verify that available DIP stages can still run if supported.

### Workflow 4 — Segmentation failure

- Upload a blank image or image without a detectable leaf.
- Verify that leaf segmentation failure is shown.
- Verify that severity is unavailable rather than 0%.
- Verify that the report records the failure.

### Workflow 5 — Different capture conditions

Run the pipeline on a small collection of images with varied lighting and backgrounds. Record failures and differences. Do not claim robustness merely because the application completes without crashing.

## 19.4 Manual UI tests

Check:

- Page title and project description.
- Upload control.
- Supported file guidance.
- Analyze button.
- Loading indicator.
- Result sections and labels.
- Image sizing and readability.
- No overlapping UI elements.
- Warnings are visible.
- Report download works.
- New uploads do not show stale results.
- The application can analyze multiple images sequentially.

## 19.5 Performance and stability tests

- Test small, medium, and large supported images.
- Check memory use during repeated analyses.
- Check that model loading is cached.
- Check that repeated uploads do not cause unbounded memory growth.
- Check that temporary files are cleaned up.
- Check that the app does not crash after several consecutive analyses.
- Record average processing time on the development machine.

---

# 20. Acceptance Criteria — Definition of Done

Do not mark the project complete until the following requirements have been checked.

## 20.1 Core functionality

- [ ] Application launches using the documented command.
- [ ] User can upload a supported image.
- [ ] Image validation works.
- [ ] Preprocessing operations work.
- [ ] HSV conversion works.
- [ ] Leaf segmentation returns a binary mask or a clear failure.
- [ ] Lesion segmentation is restricted to the leaf mask.
- [ ] Severity calculation follows the required formula.
- [ ] Experimental severity boundaries are correct.
- [ ] Classification works with an actually trained and saved model.
- [ ] Missing model is handled without fake results.
- [ ] Visualizations show the main processing stages.
- [ ] Analysis report can be downloaded.

## 20.2 Evaluation

- [ ] Dataset inspection summary is saved.
- [ ] Final class list is documented.
- [ ] Train/validation/test split is reproducible.
- [ ] Duplicate leakage has been checked.
- [ ] CNN evaluation is saved if training completed.
- [ ] MobileNetV2 evaluation is saved if training completed.
- [ ] Confusion matrix and classification metrics are saved.
- [ ] Annotated segmentation evaluation is performed if masks are available.
- [ ] Severity MAE is calculated if reference masks are available.
- [ ] Runtime is measured.
- [ ] Limitations and failure cases are documented.

## 20.3 Software quality

- [ ] Code is modular.
- [ ] Functions have meaningful names and docstrings.
- [ ] Errors are handled.
- [ ] Logging is available.
- [ ] Configuration is centralized.
- [ ] Requirements are documented.
- [ ] Automated tests pass.
- [ ] README contains setup and usage instructions.
- [ ] No mock results are presented as real results.
- [ ] No unsupported diagnosis or treatment claims are made.

---

# 21. Commands and Expected Developer Workflow

Document commands that work from the project root. Adjust them to the final project structure.

## 21.1 Install dependencies

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 21.2 Verify environment

```powershell
python scripts/check_environment.py
```

## 21.3 Inspect dataset

```powershell
python training/inspect_dataset.py
```

## 21.4 Prepare dataset

```powershell
python training/prepare_dataset.py
```

## 21.5 Train baseline CNN

```powershell
python training/train_cnn.py
```

## 21.6 Train MobileNetV2

```powershell
python training/train_mobilenet.py
```

## 21.7 Evaluate classifier

```powershell
python training/evaluate_classifier.py
```

## 21.8 Run automated tests

```powershell
python -m pytest -v
```

## 21.9 Launch application

```powershell
streamlit run app.py
```

Ensure all commands are updated to match the final implementation. If a script requires arguments, document the exact arguments and provide sensible defaults where possible.

---

# 22. Documentation Requirements

Create a useful `README.md` containing:

1. Project overview.
2. Features.
3. Technology stack.
4. Project structure.
5. Python and environment requirements.
6. Installation instructions.
7. Dataset setup instructions.
8. Supported classes and how they were selected.
9. Dataset split and duplicate-control approach.
10. Model training instructions.
11. Model file locations.
12. How to run the Streamlit application.
13. How to run tests.
14. How to generate evaluation results.
15. How to download analysis reports.
16. Known limitations.
17. Dataset attribution and usage notes.

Also create:

- `docs/DATASET_GUIDE.md`: dataset sources, structure, class inspection, selection, split, and annotations.
- `docs/MODEL_TRAINING.md`: training and evaluation procedure for CNN and MobileNetV2.
- `docs/TESTING.md`: automated and manual test instructions.
- `docs/LIMITATIONS.md`: known image-processing, classification, segmentation, and severity limitations.

---

# 23. Known Risks and Required Mitigations

| Risk | Required mitigation |
|---|---|
| Shadows or natural discoloration mistaken for disease | Restrict lesion candidates to leaf mask, tune thresholds, evaluate annotated masks, and show uncertainty |
| Controlled dataset does not generalize to field images | Evaluate compatible PlantDoc and separately collected images; report results separately |
| Duplicate images leak between splits | Use file hashes and near-duplicate checks before splitting |
| Dataset labels differ | Inspect and document class compatibility before combining data |
| Insufficient pixel-level annotations | Prepare a small manually annotated leaf/lesion set and state its size and limitations |
| Similar-looking disease symptoms | Report class-level metrics and confusion matrix; avoid claiming certainty |
| Model overfits | Monitor validation curves, use augmentation appropriately, and use a held-out test set |
| Poor leaf extraction | Validate mask quality and stop severity estimation when the mask fails |
| Color-based lesion segmentation is unreliable | Compare thresholding and K-means, document failure cases, and avoid calling candidates confirmed infection |
| TensorFlow installation incompatibility | Verify Python/TensorFlow compatibility before installation |
| Large dataset or model files | Keep data outside source control and document storage requirements |
| Slow CPU training | Use a manageable baseline, transfer learning, checkpoints, and configurable epochs |

---

# 24. Suggested Development Order

Build the system incrementally in this order. Do not begin by building the entire UI around unimplemented functions.

1. Inspect workspace and environment.
2. Create project structure and configuration.
3. Implement image loading and validation.
4. Implement preprocessing and HSV conversion.
5. Implement leaf segmentation and its tests.
6. Implement lesion segmentation and its tests.
7. Implement severity calculation and exact boundary tests.
8. Inspect datasets and finalize supported classes.
9. Create reproducible train/validation/test splits.
10. Train baseline CNN.
11. Train or investigate MobileNetV2.
12. Implement classifier inference and model metadata.
13. Implement visualization.
14. Integrate all stages in the analysis pipeline.
15. Build Streamlit interface.
16. Implement PDF and optional JSON reporting.
17. Implement classification, segmentation, severity, and runtime evaluation.
18. Run unit, integration, end-to-end, and manual tests.
19. Fix defects and rerun tests.
20. Complete README and technical documentation.

At each stage, run the relevant tests before moving on.

---

# 25. Final Instructions to Antigravity

Treat this document as the project specification.

Prioritize correctness, explainability, reproducibility, and a working end-to-end application over decorative design or unnecessary complexity.

The final application must clearly distinguish four different things:

1. **Classification:** the class predicted by the trained CNN or MobileNetV2 model.
2. **Leaf segmentation:** the pixels identified as belonging to the leaf.
3. **Candidate lesion segmentation:** the pixels identified by the image-processing method as potentially affected.
4. **Severity estimation:** the percentage of the segmented leaf area occupied by candidate lesion pixels.

These outputs are related but are not interchangeable. In particular, classification must not be used as a substitute for lesion segmentation, and severity must not be calculated without a valid leaf mask.

Do not invent experimental results. If the required dataset, trained model, or manual annotations are not supplied, implement the code and provide clear instructions for obtaining or preparing them. Report which tasks have actually been completed and which require the student to supply data, perform annotations, or run training.

The project is complete only when the application runs, its major processing stages work, its results are traceable to actual computations, its reports are generated correctly, and its tests have been executed with honest results.
