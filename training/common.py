"""Shared TensorFlow dataset loading, augmentation, and artifact-saving helpers for training."""

from __future__ import annotations

import datetime
import json
import random
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config.settings import load_class_config, load_config, resolve_path


def set_reproducible_seed(seed: int) -> None:
    """Fix Python, NumPy, and TensorFlow random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def load_manifests_and_classes(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], dict[str, int]]:
    """Load train/val/test CSV manifests and inspected class list."""
    paths = cfg.get("paths", {})
    splits_dir = resolve_path(paths.get("splits_dir", "data/splits"))
    class_cfg = load_class_config(resolve_path(paths.get("class_config_path", "config/class_config.json")))

    if not class_cfg.get("inspected") or not class_cfg.get("classes"):
        raise RuntimeError(
            "Classes have not been finalized from dataset inspection. "
            "Run `python training/inspect_dataset.py` and `python training/prepare_dataset.py` first."
        )

    classes: list[str] = list(class_cfg["classes"])
    class_to_idx: dict[str, int] = {c: int(i) for c, i in class_cfg["class_to_index"].items()}

    train_df = pd.read_csv(splits_dir / "train_manifest.csv")
    val_df = pd.read_csv(splits_dir / "val_manifest.csv")
    test_df = pd.read_csv(splits_dir / "test_manifest.csv")
    return train_df, val_df, test_df, classes, class_to_idx


def build_tf_dataset(
    df: pd.DataFrame,
    class_to_idx: dict[str, int],
    input_size: tuple[int, int],
    batch_size: int,
    preprocessing_mode: str,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build a batched tf.data.Dataset yielding (preprocessed_float32_rgb, integer_label)."""
    paths = df["image_path"].astype(str).tolist()
    labels = [class_to_idx[c] for c in df["class_label"].astype(str).tolist()]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=max(len(paths), 1), seed=seed, reshuffle_each_iteration=True)

    target_w, target_h = int(input_size[0]), int(input_size[1])

    def _load_and_preprocess(path_tensor: tf.Tensor, label_tensor: tf.Tensor):
        raw = tf.io.read_file(path_tensor)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [target_h, target_w])
        img = tf.cast(img, tf.float32)
        if preprocessing_mode == "mobilenet_v2":
            img = (img / 127.5) - 1.0
        else:
            img = img / 255.0
        return img, label_tensor

    ds = ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


def build_training_augmentation_layer(
    aug_cfg: dict[str, Any],
    value_range: tuple[float, float] = (0.0, 1.0),
) -> tf.keras.Sequential:
    """Create moderate training-only augmentation that preserves visible disease cues."""
    layers_list: list[tf.keras.layers.Layer] = []
    if aug_cfg.get("horizontal_flip", True):
        layers_list.append(tf.keras.layers.RandomFlip("horizontal"))
    rot = float(aug_cfg.get("rotation_factor", 0.08))
    if rot > 0:
        layers_list.append(tf.keras.layers.RandomRotation(rot))
    zoom = float(aug_cfg.get("zoom_factor", 0.10))
    if zoom > 0:
        layers_list.append(tf.keras.layers.RandomZoom(zoom))
    trans = float(aug_cfg.get("translation_factor", 0.08))
    if trans > 0:
        layers_list.append(tf.keras.layers.RandomTranslation(trans, trans))
    contrast = float(aug_cfg.get("contrast_factor", 0.12))
    if contrast > 0:
        layers_list.append(tf.keras.layers.RandomContrast(contrast, value_range=value_range))
    return tf.keras.Sequential(layers_list, name="training_augmentation")


def compute_balanced_class_weights(train_df: pd.DataFrame, class_to_idx: dict[str, int]) -> dict[int, float]:
    """Compute balanced class weights and log imbalance ratio."""
    y_train = np.array([class_to_idx[c] for c in train_df["class_label"].astype(str)], dtype=int)
    unique_classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=unique_classes, y=y_train)
    counts = np.bincount(y_train)
    imbalance_ratio = float(counts.max() / max(1, counts.min()))
    print(f"Training class counts: {counts.tolist()} (imbalance ratio={imbalance_ratio:.2f}x)")
    return {int(cls_id): float(w) for cls_id, w in zip(unique_classes, weights)}


def save_training_history_artifacts(
    history_dict: dict[str, list[float]],
    out_dir: Path,
    model_tag: str,
) -> None:
    """Save training history JSON and accuracy/loss curves PNG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{model_tag}_history.json").open("w", encoding="utf-8") as fh:
        json.dump(history_dict, fh, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    epochs = range(1, len(history_dict.get("loss", [])) + 1)

    if "accuracy" in history_dict:
        axes[0].plot(epochs, history_dict["accuracy"], label="Train Accuracy")
    if "val_accuracy" in history_dict:
        axes[0].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy")
    axes[0].set_title(f"{model_tag} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    if "loss" in history_dict:
        axes[1].plot(epochs, history_dict["loss"], label="Train Loss")
    if "val_loss" in history_dict:
        axes[1].plot(epochs, history_dict["val_loss"], label="Val Loss")
    axes[1].set_title(f"{model_tag} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_dir / f"{model_tag}_training_curves.png")
    plt.close(fig)


def save_model_metadata(
    model_path: Path,
    global_metadata_path: Path,
    model_name: str,
    model_version: str,
    classes: list[str],
    input_size: tuple[int, int],
    preprocessing_mode: str,
    seed: int,
    training_duration_sec: float,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save model-specific and global metadata JSON alongside the trained model."""
    metadata = {
        "model_name": model_name,
        "model_version": model_version,
        "model_path": str(model_path),
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "classes": classes,
        "class_to_index": {c: i for i, c in enumerate(classes)},
        "index_to_class": {str(i): c for i, c in enumerate(classes)},
        "input_size": [int(input_size[0]), int(input_size[1])],
        "preprocessing_mode": preprocessing_mode,
        "seed": int(seed),
        "training_duration_sec": round(float(training_duration_sec), 2),
        **(extra or {}),
    }

    sibling_path = model_path.with_suffix(".metadata.json")
    sibling_path.parent.mkdir(parents=True, exist_ok=True)
    with sibling_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    global_metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with global_metadata_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
