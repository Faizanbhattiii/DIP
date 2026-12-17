# Model Training & Evaluation Guide

## 1. Prerequisites

Ensure `training/inspect_dataset.py` and `training/prepare_dataset.py` have been run on actual dataset images so `config/class_config.json` (`inspected: true`) and `data/splits/{train,val,test}_manifest.csv` exist.

## 2. Baseline CNN

```powershell
python training/train_cnn.py --epochs 8 --batch-size 32
```
Optional `--input-size` (e.g. `--input-size 128`) can be passed for faster CPU training; the exact size is stored in `baseline_cnn.metadata.json`.
- Uses RGB images rescaled to `[0, 1]` (`preprocessing_mode: "rescale_0_1"`).
- Applies training-only moderate augmentation (horizontal flip, small rotation, zoom, translation, contrast).
- Uses `EarlyStopping`, `ModelCheckpoint`, and balanced class weights (`config.yaml`).
- Saves `models/classification/baseline_cnn.keras`, `models/classification/baseline_cnn.metadata.json`, and training curves in `outputs/evaluation/`.

## 3. MobileNetV2 Transfer Learning

```powershell
python training/train_mobilenet.py --epochs 8 --fine-tune-epochs 5 --batch-size 32
```
Optional `--input-size` (`96`, `128`, `160`, `192`, or `224`) is recorded in `mobilenetv2.metadata.json`.
- Uses `mobilenet_v2` `[-1, 1]` scaling (`preprocessing_mode: "mobilenet_v2"`).
- Stage 1 freezes the ImageNet-pretrained MobileNetV2 backbone and trains the classification head.
- Stage 2 unfreezes the top 30 backbone layers at a lower learning rate (`fine_tune_lr`).
- If offline or ImageNet weight download fails, the script exits cleanly with instructions rather than faking pretrained weights (`--weights none` is available as an explicit documented alternative).

## 4. Held-Out Test & PlantDoc Evaluation

```powershell
python training/evaluate_classifier.py --model-type baseline_cnn
python training/evaluate_classifier.py --model-type mobilenetv2
python training/compare_models.py
```
Outputs saved in `outputs/evaluation/`:
- Per-class precision/recall/F1 CSV
- Macro & weighted metrics JSON
- Confusion matrix PNG
- Side-by-side `model_comparison.csv`
- Separate PlantDoc evaluation metrics when `plantdoc_eval_manifest.csv` is present.
