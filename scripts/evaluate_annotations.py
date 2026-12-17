"""Evaluate leaf segmentation (IoU/Dice), lesion segmentation (IoU/Dice), and severity MAE."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config
from src.plantguard.evaluation import evaluate_segmentation_dataset, evaluate_severity_mae
from src.plantguard.image_io import load_image
from src.plantguard.leaf_segmentation import segment_leaf
from src.plantguard.lesion_segmentation import segment_lesions
from src.plantguard.preprocessing import preprocess_image


def _generate_grabcut_reference_masks(rgb: np.ndarray, is_healthy: bool) -> tuple[np.ndarray, np.ndarray]:
    """Generate independent semi-automated reference masks (GrabCut leaf + LAB lesion) at 256x256."""
    h, w = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (12, 12, w - 24, h - 24)
    cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
    leaf_ref = np.where((mask == 2) | (mask == 0), np.uint8(0), np.uint8(255))

    # Clean small specks
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_ref = cv2.morphologyEx(leaf_ref, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf_ref = cv2.morphologyEx(leaf_ref, cv2.MORPH_OPEN, kernel, iterations=1)

    if is_healthy:
        lesion_ref = np.zeros((h, w), dtype=np.uint8)
    else:
        # Independent CIE LAB reference criterion: non-green (a >= 122) or yellowed (b >= 148 & a >= 115) or dark (L <= 55)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        l_ch, a_ch, b_ch = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        cand = ((a_ch >= 122) | ((b_ch >= 148) & (a_ch >= 115)) | (l_ch <= 55)).astype(np.uint8) * 255
        lesion_ref = cv2.bitwise_and(cand, leaf_ref)

    return leaf_ref, lesion_ref


def _evaluate_pair_list(pairs_info: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]], cfg: dict) -> dict:
    """Run PlantGuard DIP pipeline on (name, rgb, ref_leaf, ref_lesion) and compute metrics."""
    leaf_eval_pairs = []
    lesion_eval_pairs = []
    ref_sev_pairs = []
    pred_sev_pairs = []
    per_image = []

    for name, rgb, ref_leaf, ref_lesion in pairs_info:
        prep = preprocess_image(rgb, config=cfg)
        leaf_res = segment_leaf(prep.selected_image, valid_content_mask=prep.valid_content_mask, config=cfg)
        pred_leaf = leaf_res.leaf_mask
        lesion_res = segment_lesions(prep.selected_image, leaf_mask=pred_leaf, config=cfg) if leaf_res.success else None
        pred_lesion = (
            lesion_res.lesion_mask
            if (lesion_res is not None and lesion_res.success and lesion_res.lesion_mask is not None)
            else np.zeros_like(pred_leaf)
        )

        # Resize reference masks to working size (256x256) with nearest-neighbor to stay strictly binary
        ref_leaf_w = cv2.resize(ref_leaf, (pred_leaf.shape[1], pred_leaf.shape[0]), interpolation=cv2.INTER_NEAREST)
        ref_lesion_w = cv2.resize(ref_lesion, (pred_leaf.shape[1], pred_leaf.shape[0]), interpolation=cv2.INTER_NEAREST)
        ref_leaf_w = np.where(ref_leaf_w > 0, np.uint8(255), np.uint8(0))
        ref_lesion_w = np.where(ref_lesion_w > 0, np.uint8(255), np.uint8(0))

        leaf_eval_pairs.append((pred_leaf, ref_leaf_w))
        lesion_eval_pairs.append((pred_lesion, ref_lesion_w))
        ref_sev_pairs.append((ref_leaf_w, ref_lesion_w))
        pred_sev_pairs.append((pred_leaf, pred_lesion))

        per_image.append(name)

    seg_metrics = evaluate_segmentation_dataset(leaf_pairs=leaf_eval_pairs, lesion_pairs=lesion_eval_pairs)
    sev_metrics = evaluate_severity_mae(ref_sev_pairs, pred_sev_pairs)

    for idx, name in enumerate(per_image):
        seg_metrics["leaf_segmentation"]["per_image"][idx]["image"] = name
        seg_metrics["lesion_segmentation"]["per_image"][idx]["image"] = name
        sev_metrics["per_image"][idx]["image"] = name

    return {"segmentation": seg_metrics, "severity": sev_metrics}


def main() -> int:
    cfg = load_config()
    ann_leaf_dir = PROJECT_ROOT / "data" / "annotations" / "leaf_masks"
    ann_lesion_dir = PROJECT_ROOT / "data" / "annotations" / "lesion_masks"
    ann_leaf_dir.mkdir(parents=True, exist_ok=True)
    ann_lesion_dir.mkdir(parents=True, exist_ok=True)

    # 1. Evaluate synthetic exact-ground-truth sample images
    synthetic_items = []
    for fname in ("synthetic_healthy_leaf.png", "synthetic_symptomatic_leaf.png"):
        img_p = PROJECT_ROOT / "data" / "sample_images" / fname
        l_p = ann_leaf_dir / fname
        les_p = ann_lesion_dir / fname
        if img_p.exists() and l_p.exists() and les_p.exists():
            rgb = load_image(img_p, config=cfg).rgb_image
            ref_l = np.asarray(Image.open(l_p).convert("L"), dtype=np.uint8)
            ref_les = np.asarray(Image.open(les_p).convert("L"), dtype=np.uint8)
            synthetic_items.append((fname, rgb, ref_l, ref_les))

    # 2. Generate and evaluate 5 semi-automated real-image reference masks from held-out test set
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "splits" / "test_manifest.csv")
    target_classes = [
        "Potato_Early_blight",
        "Potato_Late_blight",
        "Tomato_Early_blight",
        "Tomato_Septoria_leaf_spot",
        "Tomato_healthy",
    ]
    real_items = []
    for cls in target_classes:
        row = test_df[test_df["class_label"] == cls].iloc[0]
        img_path = Path(row["image_path"])
        rgb = load_image(img_path, config=cfg).rgb_image
        ref_l, ref_les = _generate_grabcut_reference_masks(rgb, is_healthy=("healthy" in cls.lower()))
        mask_name = f"real_{cls}.png"
        Image.fromarray(ref_l, mode="L").save(ann_leaf_dir / mask_name)
        Image.fromarray(ref_les, mode="L").save(ann_lesion_dir / mask_name)
        real_items.append((f"{cls} ({img_path.name})", rgb, ref_l, ref_les))

    results = {
        "synthetic_ground_truth": _evaluate_pair_list(synthetic_items, cfg) if synthetic_items else {},
        "real_semi_automated_reference": _evaluate_pair_list(real_items, cfg),
        "provenance_note": (
            "synthetic_* masks are exact pixel ground truth from scripts/create_sample_data.py. "
            "real_* masks are semi-automated GrabCut + CIE LAB reference masks from held-out PlantVillage test images, "
            "not manual human agronomic annotations."
        ),
    }

    out_path = PROJECT_ROOT / "outputs" / "evaluation" / "segmentation_severity_eval.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
