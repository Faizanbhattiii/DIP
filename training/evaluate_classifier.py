"""Evaluate trained PlantGuard classifier(s) strictly on held-out test and PlantDoc splits."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config, resolve_path
from src.plantguard.evaluation import evaluate_classification
from training.common import build_tf_dataset, load_manifests_and_classes


def evaluate_saved_model(
    model_path: Path,
    metadata_path: Path,
    manifest_df: pd.DataFrame,
    classes: list[str],
    class_to_idx: dict[str, int],
    output_dir: Path,
    prefix: str,
    batch_size: int = 32,
) -> dict:
    """Load saved model and evaluate on a given manifest DataFrame."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)

    input_size_raw = meta.get("input_size", [224, 224])
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))
    prep_mode = str(meta.get("preprocessing_mode", "rescale_0_1"))

    t_load0 = time.perf_counter()
    model = tf.keras.models.load_model(str(model_path), compile=False)
    load_time_ms = (time.perf_counter() - t_load0) * 1000.0

    ds = build_tf_dataset(
        manifest_df,
        class_to_idx=class_to_idx,
        input_size=input_size,
        batch_size=batch_size,
        preprocessing_mode=prep_mode,
        shuffle=False,
    )

    t_inf0 = time.perf_counter()
    preds = model.predict(ds, verbose=0)
    inf_total_ms = (time.perf_counter() - t_inf0) * 1000.0

    y_pred = np.argmax(preds, axis=1)
    y_true = np.array([class_to_idx[c] for c in manifest_df["class_label"].astype(str)], dtype=int)

    summary = evaluate_classification(y_true, y_pred, classes, output_dir=output_dir, prefix=prefix)
    summary["model_name"] = meta.get("model_name", model_path.stem)
    summary["model_load_ms"] = round(load_time_ms, 2)
    summary["inference_total_ms"] = round(inf_total_ms, 2)
    summary["inference_per_image_ms"] = round(inf_total_ms / max(1, len(manifest_df)), 2)

    with (output_dir / f"{prefix}_metrics_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> int:
    cfg = load_config()
    cls_cfg = cfg.get("classification", {})
    paths = cfg.get("paths", {})
    tr_cfg = cfg.get("training", {})

    parser = argparse.ArgumentParser(description="Evaluate trained PlantGuard classifier on held-out test split.")
    parser.add_argument("--model-type", choices=["baseline_cnn", "mobilenetv2"], default=cls_cfg.get("active_model_type", "mobilenetv2"))
    args = parser.parse_args()

    _, _, test_df, classes, class_to_idx = load_manifests_and_classes(cfg)
    eval_dir = resolve_path(paths.get("evaluation_dir", "outputs/evaluation"))
    splits_dir = resolve_path(paths.get("splits_dir", "data/splits"))

    model_rel = (
        cls_cfg.get("mobilenet_model_path", "models/classification/mobilenetv2.keras")
        if args.model_type == "mobilenetv2"
        else cls_cfg.get("baseline_cnn_model_path", "models/classification/baseline_cnn.keras")
    )
    model_path = resolve_path(model_rel)
    meta_path = model_path.with_suffix(".metadata.json")
    if not meta_path.exists():
        meta_path = resolve_path(cls_cfg.get("metadata_path", "models/metadata/model_metadata.json"))

    test_summary = evaluate_saved_model(
        model_path=model_path,
        metadata_path=meta_path,
        manifest_df=test_df,
        classes=classes,
        class_to_idx=class_to_idx,
        output_dir=eval_dir,
        prefix=f"{args.model_type}_test",
        batch_size=int(tr_cfg.get("batch_size", 32)),
    )
    print(f"[{args.model_type} | PlantVillage Test] Accuracy={test_summary['accuracy']:.4f}, Macro-F1={test_summary['macro_f1']:.4f}")

    # Separately evaluate PlantDoc if compatible manifest exists
    plantdoc_manifest = splits_dir / "plantdoc_eval_manifest.csv"
    if plantdoc_manifest.exists():
        pd_df = pd.read_csv(plantdoc_manifest)
        if not pd_df.empty:
            pd_summary = evaluate_saved_model(
                model_path=model_path,
                metadata_path=meta_path,
                manifest_df=pd_df,
                classes=classes,
                class_to_idx=class_to_idx,
                output_dir=eval_dir,
                prefix=f"{args.model_type}_plantdoc",
                batch_size=int(tr_cfg.get("batch_size", 32)),
            )
            print(f"[{args.model_type} | PlantDoc Eval] Accuracy={pd_summary['accuracy']:.4f}, Macro-F1={pd_summary['macro_f1']:.4f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
