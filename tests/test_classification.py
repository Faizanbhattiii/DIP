"""Unit tests for disease classification inference and model-caching behavior."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.plantguard.classification import (
    classify_leaf,
    clear_model_cache,
    preprocess_for_classifier,
)


def test_missing_model_returns_unavailable(tmp_path: Path, synthetic_leaf_bundle):
    rgb, _, _ = synthetic_leaf_bundle
    clear_model_cache()
    res = classify_leaf(
        rgb,
        model_path=tmp_path / "does_not_exist.keras",
        metadata_path=tmp_path / "missing_meta.json",
    )
    assert res.available is False
    assert res.predicted_class is None
    assert res.confidence is None
    assert res.setup_instructions is not None


def test_missing_class_mapping_reported(tmp_path: Path, synthetic_leaf_bundle):
    rgb, _, _ = synthetic_leaf_bundle
    clear_model_cache()
    fake_model = tmp_path / "model.keras"
    fake_model.write_bytes(b"placeholder")
    empty_meta = tmp_path / "meta.json"
    empty_meta.write_text(json.dumps({"classes": []}), encoding="utf-8")

    # Point class_config_path to a non-existent file so fallback also has no classes
    cfg = {"paths": {"class_config_path": str(tmp_path / "no_classes.json")}}
    res = classify_leaf(rgb, config=cfg, model_path=fake_model, metadata_path=empty_meta)
    assert res.available is False
    assert any("class-label mapping" in e.lower() for e in res.errors)


def test_preprocess_modes():
    rgb = np.full((100, 100, 3), 255, dtype=np.uint8)
    b1 = preprocess_for_classifier(rgb, input_size=(224, 224), preprocessing_mode="rescale_0_1")
    b2 = preprocess_for_classifier(rgb, input_size=(224, 224), preprocessing_mode="mobilenet_v2")
    assert b1.shape == (1, 224, 224, 3)
    assert np.allclose(b1, 1.0)
    assert np.allclose(b2, 1.0)

    zero_rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    z2 = preprocess_for_classifier(zero_rgb, input_size=(224, 224), preprocessing_mode="mobilenet_v2")
    assert np.allclose(z2, -1.0)


def test_inference_caching_mapping_and_invalid_output(tmp_path: Path, synthetic_leaf_bundle):
    rgb, _, _ = synthetic_leaf_bundle
    clear_model_cache()

    model_file = tmp_path / "dummy.keras"
    model_file.write_bytes(b"weights")
    meta_file = tmp_path / "dummy.metadata.json"
    meta_file.write_text(
        json.dumps(
            {
                "model_name": "TestNet",
                "model_version": "0.1",
                "classes": ["Potato_Healthy", "Tomato_Early_Blight", "Tomato_Healthy"],
                "index_to_class": {"0": "Potato_Healthy", "1": "Tomato_Early_Blight", "2": "Tomato_Healthy"},
                "input_size": [64, 64],
                "preprocessing_mode": "rescale_0_1",
            }
        ),
        encoding="utf-8",
    )

    load_calls = 0

    class DummyModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 64, 64, 3)
            return np.array([[0.10, 0.80, 0.10]], dtype=np.float32)

    def fake_loader(_path: Path):
        nonlocal load_calls
        load_calls += 1
        return DummyModel()

    res1 = classify_leaf(rgb, model_path=model_file, metadata_path=meta_file, model_loader=fake_loader)
    res2 = classify_leaf(rgb, model_path=model_file, metadata_path=meta_file, model_loader=fake_loader)

    assert load_calls == 1
    assert res1.available is True
    assert res1.predicted_class == "Tomato_Early_Blight"
    assert res1.confidence == 0.8
    assert len(res1.ranked_scores) == 3
    assert res2.predicted_class == "Tomato_Early_Blight"

    # Invalid output dimension handling
    clear_model_cache()

    class BadModel:
        def predict(self, batch, verbose=0):
            return np.array([[0.5, 0.5]], dtype=np.float32)

    res_bad = classify_leaf(
        rgb,
        model_path=model_file,
        metadata_path=meta_file,
        model_loader=lambda _p: BadModel(),
    )
    assert res_bad.available is False
    assert any("does not match" in e.lower() for e in res_bad.errors)
