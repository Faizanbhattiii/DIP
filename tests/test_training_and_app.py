"""Unit tests for dataset inspection/splitting leakage rules and Streamlit app smoke tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from training.inspect_dataset import inspect_datasets
from training.prepare_dataset import prepare_dataset_splits


def test_dataset_inspection_and_duplicate_safe_splitting(tmp_path: Path):
    pv_dir = tmp_path / "plantvillage"
    classes = ["Tomato___Early_blight", "Tomato___healthy", "Grape___Black_rot"]
    rng = np.random.default_rng(123)

    for cls in classes:
        cls_dir = pv_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(25):
            # Create distinct images so they don't all collapse into 1 duplicate group
            arr = rng.integers(0, 255, size=(48, 48, 3), dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{i}.png")

    # Add an exact duplicate inside Tomato___healthy (should be deduplicated before splitting)
    dup_src = (pv_dir / "Tomato___healthy" / "img_0.png").read_bytes()
    (pv_dir / "Tomato___healthy" / "img_0_dup.png").write_bytes(dup_src)

    # Add an unreadable corrupt image
    (pv_dir / "Tomato___healthy" / "corrupt.png").write_bytes(b"broken")

    insp_csv = tmp_path / "inspection.csv"
    dist_png = tmp_path / "dist.png"
    df = inspect_datasets(pv_dir, tmp_path / "plantdoc_missing", insp_csv, dist_png)

    assert insp_csv.exists()
    assert dist_png.exists()
    assert int((~df["readable"]).sum()) == 1

    splits_dir = tmp_path / "splits"
    class_cfg_path = tmp_path / "class_config.json"
    summary = prepare_dataset_splits(
        inspection_csv=insp_csv,
        splits_dir=splits_dir,
        class_config_path=class_cfg_path,
        min_samples_per_class=20,
        seed=42,
    )

    # Out-of-scope Grape class must be excluded; only target classes kept
    assert summary["classes"] == ["Tomato_Early_blight", "Tomato_healthy"]
    assert "Grape___Black_rot" in summary["excluded_classes"]

    train_df = pd.read_csv(splits_dir / "train_manifest.csv")
    val_df = pd.read_csv(splits_dir / "val_manifest.csv")
    test_df = pd.read_csv(splits_dir / "test_manifest.csv")

    # No group_id overlap across splits
    g_train = set(train_df["group_id"])
    g_val = set(val_df["group_id"])
    g_test = set(test_df["group_id"])
    assert g_train.isdisjoint(g_val)
    assert g_train.isdisjoint(g_test)
    assert g_val.isdisjoint(g_test)


def test_streamlit_app_renders_cleanly():
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert any("PlantGuard" in t.value for t in at.title)
