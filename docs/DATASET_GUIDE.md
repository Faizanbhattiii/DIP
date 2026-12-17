# Dataset Guide

## 1. Sources & Usage Terms

PlantGuard investigates two public plant-leaf datasets:

1. **PlantVillage:** <https://github.com/spMohanty/PlantVillage-Dataset>
   - Controlled laboratory-style single-leaf images against uniform backgrounds.
   - Review repository license and citation requirements before downloading or redistributing.
2. **PlantDoc:** <https://github.com/pratikkayal/PlantDoc-Dataset>
   - Field-style leaf photographs with varied lighting, clutter, and natural backgrounds.
   - Review repository license and usage terms before downloading.

Place extracted class folders under:
- `data/raw/plantvillage/<class_folder>/<image_files>`
- `data/raw/plantdoc/<class_folder>/<image_files>`

## 2. Dataset Inspection

Run:
```powershell
python training/inspect_dataset.py
```
Outputs:
- `outputs/evaluation/dataset_inspection.csv` (`image_path`, `dataset_source`, `class_label`, `width`, `height`, `file_size`, `readable`, `file_hash`, `dhash`, `error`)
- `outputs/evaluation/class_distribution.png`

Corrupt/unreadable files are reported without silent deletion.

## 3. Class Selection & Duplicate-Safe Splitting

Run:
```powershell
python training/prepare_dataset.py
```
Behavior:
- Filters inspected labels for Tomato and Potato categories meeting `--min-samples` (default `20`).
- Records selected classes and excluded classes (with reasons) in `config/class_config.json`.
- Groups exact SHA-256 duplicates and near-duplicate perceptual `dhash` matches (Hamming distance <= 4) into a shared `group_id` before applying a stratified 70% train / 15% validation / 15% test split (`StratifiedGroupKFold`).
- Keeps PlantDoc separate in `data/splits/plantdoc_eval_manifest.csv` so cross-domain performance is evaluated independently rather than leaked into PlantVillage training.

## 4. Pixel-Level Annotations for Segmentation & Severity

Store manually annotated binary masks (`0` background, `255` foreground) matching original image dimensions in:
- `data/annotations/leaf_masks/`
- `data/annotations/lesion_masks/`

Lesion annotations must remain strictly inside the corresponding leaf mask. Never evaluate segmentation IoU/Dice against a disease class label.
