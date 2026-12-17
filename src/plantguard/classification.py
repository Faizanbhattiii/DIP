"""Disease classification inference and model-loading utilities for PlantGuard."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from config.settings import load_class_config, load_config, resolve_path

logger = logging.getLogger("plantguard.classification")

_MODEL_CACHE: dict[tuple[str, float], Any] = {}
_CACHE_LOCK = threading.Lock()


@dataclass
class ClassificationResult:
    """Structured result of leaf disease classification inference."""

    available: bool
    predicted_class: str | None
    confidence: float | None
    ranked_scores: list[dict[str, Any]] = field(default_factory=list)
    model_name: str | None = None
    model_version: str | None = None
    model_path: str | None = None
    preprocessing_used: str | None = None
    low_confidence_warning: bool = False
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    setup_instructions: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary dictionary."""
        return {
            "available": self.available,
            "predicted_class": self.predicted_class,
            "confidence": self.confidence,
            "ranked_scores": list(self.ranked_scores),
            "model_name": self.model_name,
            "model_version": self.model_version,
            "model_path": self.model_path,
            "preprocessing_used": self.preprocessing_used,
            "low_confidence_warning": self.low_confidence_warning,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "setup_instructions": self.setup_instructions,
        }


def clear_model_cache() -> None:
    """Clear the in-memory model cache (primarily for tests)."""
    with _CACHE_LOCK:
        _MODEL_CACHE.clear()


def _default_keras_loader(model_path: Path) -> Any:
    """Load a saved TensorFlow/Keras model lazily."""
    import tensorflow as tf

    return tf.keras.models.load_model(str(model_path), compile=False)


def get_cached_model(
    model_path: str | Path,
    loader: Callable[[Path], Any] | None = None,
) -> tuple[Any, bool]:
    """Load a model once and reuse it from cache across repeated calls.

    Returns:
        (model_object, cache_hit)
    """
    resolved = Path(model_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Model file does not exist: {resolved}")

    mtime = resolved.stat().st_mtime
    cache_key = (str(resolved), mtime)
    load_fn = loader or _default_keras_loader

    with _CACHE_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key], True
        model = load_fn(resolved)
        _MODEL_CACHE[cache_key] = model
        return model, False


def preprocess_for_classifier(
    rgb_image: np.ndarray,
    input_size: tuple[int, int] = (224, 224),
    preprocessing_mode: str = "rescale_0_1",
) -> np.ndarray:
    """Resize and preprocess an RGB uint8 image strictly according to model metadata."""
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got shape {rgb_image.shape}.")

    target_w, target_h = int(input_size[0]), int(input_size[1])
    interp = cv2.INTER_AREA if (rgb_image.shape[1] > target_w or rgb_image.shape[0] > target_h) else cv2.INTER_LINEAR
    resized = cv2.resize(rgb_image, (target_w, target_h), interpolation=interp).astype(np.float32)

    mode = preprocessing_mode.lower()
    if mode in ("mobilenetv2", "mobilenet_v2", "scale_-1_1"):
        # Equivalent to tf.keras.applications.mobilenet_v2.preprocess_input on RGB float32 [0, 255].
        processed = (resized / 127.5) - 1.0
    elif mode in ("raw_0_255", "none", "internal_rescaling"):
        processed = resized
    else:
        processed = resized / 255.0

    return np.expand_dims(processed, axis=0)


def _resolve_model_and_metadata(
    config: dict[str, Any],
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Resolve model path and load associated metadata + class mapping."""
    cls_cfg = config.get("classification", {})
    active_type = str(cls_cfg.get("active_model_type", "mobilenetv2")).lower()

    if model_path is not None:
        resolved_model = Path(model_path)
    else:
        default_rel = (
            cls_cfg.get("mobilenet_model_path", "models/classification/mobilenetv2.keras")
            if active_type == "mobilenetv2"
            else cls_cfg.get("baseline_cnn_model_path", "models/classification/baseline_cnn.keras")
        )
        resolved_model = resolve_path(default_rel)

    if metadata_path is not None:
        resolved_meta = Path(metadata_path)
    else:
        # Prefer model-adjacent metadata file if present, else global metadata_path.
        sibling_meta = resolved_model.with_suffix(".metadata.json")
        resolved_meta = sibling_meta if sibling_meta.exists() else resolve_path(
            cls_cfg.get("metadata_path", "models/metadata/model_metadata.json")
        )

    metadata: dict[str, Any] = {}
    if resolved_meta.exists() and resolved_meta.is_file():
        with resolved_meta.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)

    if not metadata.get("classes"):
        class_cfg = load_class_config(resolve_path(config.get("paths", {}).get("class_config_path", "config/class_config.json")))
        if class_cfg.get("classes"):
            metadata.setdefault("classes", class_cfg["classes"])
            metadata.setdefault("index_to_class", class_cfg.get("index_to_class", {}))

    return resolved_model, metadata


def _extract_class_names(metadata: dict[str, Any]) -> list[str]:
    """Extract ordered list of class labels from model metadata."""
    idx_map = metadata.get("index_to_class")
    if isinstance(idx_map, dict) and idx_map:
        try:
            ordered = [idx_map[str(i)] for i in sorted(int(k) for k in idx_map.keys())]
            if ordered:
                return [str(x) for x in ordered]
        except Exception:
            pass
    classes = metadata.get("classes")
    if isinstance(classes, list) and classes:
        return [str(c) for c in classes]
    return []


def classify_leaf(
    rgb_image: np.ndarray,
    config: dict[str, Any] | None = None,
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
    model_loader: Callable[[Path], Any] | None = None,
) -> ClassificationResult:
    """Run disease classification inference using an actually trained model and saved mapping.

    Never fabricates predictions when model weights or class mappings are missing.
    """
    cfg = config or load_config()
    cls_cfg = cfg.get("classification", {})
    precision = int(cls_cfg.get("confidence_display_precision", 2))
    low_conf_thresh = float(cls_cfg.get("low_confidence_threshold", 0.60))
    entropy_thresh = float(cls_cfg.get("entropy_warning_threshold", 1.20))

    setup_hint = (
        "Train a classifier after preparing datasets:\n"
        "  1. python training/inspect_dataset.py\n"
        "  2. python training/prepare_dataset.py\n"
        "  3. python training/train_cnn.py  (or python training/train_mobilenet.py)"
    )

    resolved_model, metadata = _resolve_model_and_metadata(cfg, model_path=model_path, metadata_path=metadata_path)

    if not resolved_model.exists() or not resolved_model.is_file():
        msg = f"Trained model file not found at '{resolved_model}'. Classification is unavailable."
        logger.warning(msg)
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_path=str(resolved_model),
            errors=[msg],
            setup_instructions=setup_hint,
        )

    class_names = _extract_class_names(metadata)
    if not class_names:
        msg = (
            "Saved class-label mapping is missing or empty. "
            "Cannot map model output indices to disease labels."
        )
        logger.error(msg)
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_path=str(resolved_model),
            errors=[msg],
            setup_instructions=setup_hint,
        )

    input_size_raw = metadata.get("input_size") or cls_cfg.get("model_input_size", [224, 224])
    input_size = (int(input_size_raw[0]), int(input_size_raw[1]))
    prep_mode = str(metadata.get("preprocessing_mode", "rescale_0_1"))
    model_name = str(metadata.get("model_name", resolved_model.stem))
    model_version = str(metadata.get("model_version", "1.0"))

    try:
        model, cache_hit = get_cached_model(resolved_model, loader=model_loader)
        logger.debug("Model '%s' ready (cache_hit=%s)", resolved_model.name, cache_hit)
    except Exception as exc:
        msg = f"Failed to load model '{resolved_model}': {exc}"
        logger.exception(msg)
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_name=model_name,
            model_version=model_version,
            model_path=str(resolved_model),
            errors=[msg],
            setup_instructions=setup_hint,
        )

    try:
        batch = preprocess_for_classifier(rgb_image, input_size=input_size, preprocessing_mode=prep_mode)
        raw_preds = model.predict(batch, verbose=0) if hasattr(model, "predict") else model(batch)
        scores = np.asarray(raw_preds, dtype=np.float64)
        if scores.ndim == 2:
            scores = scores[0]
        elif scores.ndim != 1:
            raise ValueError(f"Unexpected model output shape: {scores.shape}")
    except Exception as exc:
        msg = f"Inference failed: {exc}"
        logger.exception(msg)
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_name=model_name,
            model_version=model_version,
            model_path=str(resolved_model),
            errors=[msg],
        )

    if scores.shape[0] != len(class_names):
        msg = (
            f"Model output dimension ({scores.shape[0]}) does not match saved class-mapping "
            f"length ({len(class_names)})."
        )
        logger.error(msg)
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_name=model_name,
            model_version=model_version,
            model_path=str(resolved_model),
            errors=[msg],
        )

    if not np.all(np.isfinite(scores)):
        return ClassificationResult(
            available=False,
            predicted_class=None,
            confidence=None,
            model_name=model_name,
            model_version=model_version,
            model_path=str(resolved_model),
            errors=["Model produced non-finite (NaN/Inf) output scores."],
        )

    # Normalize via softmax only if raw logits fall outside [0, 1] or do not sum to ~1.
    score_sum = float(np.sum(scores))
    if np.any(scores < 0.0) or np.any(scores > 1.0) or abs(score_sum - 1.0) > 1e-2:
        shifted = scores - np.max(scores)
        exp_scores = np.exp(shifted)
        probs = exp_scores / np.sum(exp_scores)
    else:
        probs = np.clip(scores, 0.0, 1.0)
        if score_sum > 0:
            probs = probs / score_sum

    top_idx = int(np.argmax(probs))
    predicted_class = class_names[top_idx]
    confidence = float(probs[top_idx])

    ranked_indices = np.argsort(-probs)
    ranked_scores = [
        {
            "class_name": class_names[int(idx)],
            "score": round(float(probs[int(idx)]), max(4, precision + 2)),
            "percent": round(float(probs[int(idx)]) * 100.0, precision),
        }
        for idx in ranked_indices
    ]

    warnings: list[str] = [
        "Model prediction reflects visual pattern similarity to training classes and is not a confirmed diagnosis."
    ]
    low_conf = confidence < low_conf_thresh
    if low_conf:
        warnings.append(
            f"Low model confidence ({confidence * 100:.{precision}f}% < {low_conf_thresh * 100:.0f}%). "
            "The leaf may be outside trained classes, poorly lit, or visually ambiguous."
        )

    # Shannon entropy check across class probabilities (experimental uncertainty signal).
    clipped = np.clip(probs, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    if len(class_names) > 2 and entropy > entropy_thresh:
        warnings.append(
            f"High prediction entropy ({entropy:.2f}) across classes; treat prediction with extra caution."
        )

    return ClassificationResult(
        available=True,
        predicted_class=predicted_class,
        confidence=round(confidence, 4),
        ranked_scores=ranked_scores,
        model_name=model_name,
        model_version=model_version,
        model_path=str(resolved_model),
        preprocessing_used=prep_mode,
        low_confidence_warning=low_conf,
        warnings=warnings,
    )
