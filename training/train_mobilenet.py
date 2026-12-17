"""Train a MobileNetV2 transfer-learning classifier for PlantGuard."""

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


def build_mobilenetv2_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    weights: str | None = "imagenet",
    augmentation_layer: tf.keras.Sequential | None = None,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    """Construct MobileNetV2 transfer-learning model with a frozen pretrained base."""
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights=weights,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=input_shape, name="mobilenet_rgb_input")
    x = augmentation_layer(inputs) if augmentation_layer is not None else inputs
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="plantguard_mobilenetv2")
    return model, base_model


def main() -> int:
    cfg = load_config()
    tr_cfg = cfg.get("training", {})
    cls_cfg = cfg.get("classification", {})
    paths = cfg.get("paths", {})

    parser = argparse.ArgumentParser(description="Train PlantGuard MobileNetV2 classifier.")
    parser.add_argument("--epochs", type=int, default=int(tr_cfg.get("epochs", 20)))
    parser.add_argument("--fine-tune-epochs", type=int, default=int(tr_cfg.get("fine_tune_epochs", 10)))
    parser.add_argument("--batch-size", type=int, default=int(tr_cfg.get("batch_size", 32)))
    parser.add_argument("--learning-rate", type=float, default=float(tr_cfg.get("learning_rate", 1e-3)))
    parser.add_argument("--fine-tune-lr", type=float, default=float(tr_cfg.get("fine_tune_learning_rate", 1e-4)))
    parser.add_argument("--weights", default="imagenet", choices=["imagenet", "none"])
    parser.add_argument("--input-size", type=int, default=None, help="Square input dimension (96, 128, 160, 192, or 224).")
    args = parser.parse_args()

    seed = int(tr_cfg.get("seed", 42))
    set_reproducible_seed(seed)

    train_df, val_df, _, classes, class_to_idx = load_manifests_and_classes(cfg)
    input_size_raw = [args.input_size, args.input_size] if args.input_size else cls_cfg.get("model_input_size", [224, 224])
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))

    train_ds = build_tf_dataset(
        train_df, class_to_idx, input_size, args.batch_size, preprocessing_mode="mobilenet_v2", shuffle=True, seed=seed
    )
    val_ds = build_tf_dataset(
        val_df, class_to_idx, input_size, args.batch_size, preprocessing_mode="mobilenet_v2", shuffle=False, seed=seed
    )

    weights_arg = None if args.weights == "none" else "imagenet"
    aug_layer = build_training_augmentation_layer(tr_cfg.get("augmentation", {}), value_range=(-1.0, 1.0))

    try:
        model, base_model = build_mobilenetv2_model(
            input_shape=(input_size[1], input_size[0], 3),
            num_classes=len(classes),
            weights=weights_arg,
            augmentation_layer=aug_layer,
        )
    except Exception as exc:
        print(
            f"ERROR: Could not load MobileNetV2 with weights='{weights_arg}': {exc}\n"
            "If offline or unable to download ImageNet weights, re-run with `--weights none` "
            "or train the Baseline CNN via `python training/train_cnn.py`."
        )
        return 1

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model_path = resolve_path(cls_cfg.get("mobilenet_model_path", "models/classification/mobilenetv2.keras"))
    ckpt_path = resolve_path(paths.get("checkpoints_dir", "models/checkpoints")) / "mobilenetv2_best.keras"
    eval_dir = resolve_path(paths.get("evaluation_dir", "outputs/evaluation"))
    global_meta_path = resolve_path(cls_cfg.get("metadata_path", "models/metadata/model_metadata.json"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    patience = int(tr_cfg.get("early_stopping_patience", 5))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(filepath=str(ckpt_path), monitor="val_accuracy", save_best_only=True),
    ]
    class_weights = (
        compute_balanced_class_weights(train_df, class_to_idx)
        if bool(tr_cfg.get("use_class_weights", True))
        else None
    )

    t0 = time.perf_counter()
    # Stage 1: train classification head with frozen MobileNetV2 backbone
    hist1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    combined_history = {k: list(v) for k, v in hist1.history.items()}

    # Stage 2: optional fine-tuning of upper MobileNetV2 layers
    if args.fine_tune_epochs > 0:
        base_model.trainable = True
        fine_tune_at = max(0, len(base_model.layers) - 30)
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=args.fine_tune_lr),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        hist2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=callbacks,
            class_weight=class_weights,
        )
        for k, v in hist2.history.items():
            combined_history.setdefault(k, []).extend(list(v))

    duration = time.perf_counter() - t0
    model.save(str(model_path))
    save_training_history_artifacts(combined_history, eval_dir, "mobilenetv2")
    save_model_metadata(
        model_path=model_path,
        global_metadata_path=global_meta_path,
        model_name="MobileNetV2 Transfer Learning",
        model_version="1.0",
        classes=classes,
        input_size=input_size,
        preprocessing_mode="mobilenet_v2",
        seed=seed,
        training_duration_sec=duration,
        extra={
            "pretrained_weights": weights_arg or "none",
            "epochs_head": len(hist1.history.get("loss", [])),
            "batch_size": args.batch_size,
        },
    )
    print(f"Saved MobileNetV2 model to {model_path} in {duration:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
