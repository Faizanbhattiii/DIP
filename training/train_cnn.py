"""Train a baseline Convolutional Neural Network (CNN) for PlantGuard."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config, resolve_path
from training.common import (
    build_tf_dataset,
    build_training_augmentation_layer,
    compute_balanced_class_weights,
    load_manifests_and_classes,
    save_model_metadata,
    save_training_history_artifacts,
    set_reproducible_seed,
)


def build_baseline_cnn(
    input_shape: tuple[int, int, int],
    num_classes: int,
    augmentation_layer: tf.keras.Sequential | None = None,
) -> tf.keras.Model:
    """Build a compact explainable baseline CNN with Conv+ReLU+MaxPool blocks."""
    inputs = tf.keras.Input(shape=input_shape, name="rgb_input")
    x = augmentation_layer(inputs) if augmentation_layer is not None else inputs

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D((2, 2))(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="plantguard_baseline_cnn")


def main() -> int:
    cfg = load_config()
    tr_cfg = cfg.get("training", {})
    cls_cfg = cfg.get("classification", {})
    paths = cfg.get("paths", {})

    parser = argparse.ArgumentParser(description="Train PlantGuard baseline CNN classifier.")
    parser.add_argument("--epochs", type=int, default=int(tr_cfg.get("epochs", 20)))
    parser.add_argument("--batch-size", type=int, default=int(tr_cfg.get("batch_size", 32)))
    parser.add_argument("--learning-rate", type=float, default=float(tr_cfg.get("learning_rate", 1e-3)))
    parser.add_argument("--input-size", type=int, default=None, help="Square input dimension (e.g. 128 or 224).")
    args = parser.parse_args()

    seed = int(tr_cfg.get("seed", 42))
    set_reproducible_seed(seed)

    train_df, val_df, _, classes, class_to_idx = load_manifests_and_classes(cfg)
    input_size_raw = [args.input_size, args.input_size] if args.input_size else cls_cfg.get("model_input_size", [224, 224])
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))

    train_ds = build_tf_dataset(
        train_df, class_to_idx, input_size, args.batch_size, preprocessing_mode="rescale_0_1", shuffle=True, seed=seed
    )
    val_ds = build_tf_dataset(
        val_df, class_to_idx, input_size, args.batch_size, preprocessing_mode="rescale_0_1", shuffle=False, seed=seed
    )

    aug_layer = build_training_augmentation_layer(tr_cfg.get("augmentation", {}))
    model = build_baseline_cnn(
        input_shape=(input_size[1], input_size[0], 3),
        num_classes=len(classes),
        augmentation_layer=aug_layer,
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path = resolve_path(cls_cfg.get("baseline_cnn_model_path", "models/classification/baseline_cnn.keras"))
    ckpt_path = resolve_path(paths.get("checkpoints_dir", "models/checkpoints")) / "baseline_cnn_best.keras"
    eval_dir = resolve_path(paths.get("evaluation_dir", "outputs/evaluation"))
    global_meta_path = resolve_path(cls_cfg.get("metadata_path", "models/metadata/model_metadata.json"))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=int(tr_cfg.get("early_stopping_patience", 5)),
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(ckpt_path),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    class_weights = (
        compute_balanced_class_weights(train_df, class_to_idx)
        if bool(tr_cfg.get("use_class_weights", True))
        else None
    )

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )
    duration = time.perf_counter() - t0

    model.save(str(model_path))
    save_training_history_artifacts(history.history, eval_dir, "baseline_cnn")
    save_model_metadata(
        model_path=model_path,
        global_metadata_path=global_meta_path,
        model_name="Baseline CNN",
        model_version="1.0",
        classes=classes,
        input_size=input_size,
        preprocessing_mode="rescale_0_1",
        seed=seed,
        training_duration_sec=duration,
        extra={"epochs_ran": len(history.history.get("loss", [])), "batch_size": args.batch_size},
    )
    print(f"Saved Baseline CNN model to {model_path} in {duration:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
