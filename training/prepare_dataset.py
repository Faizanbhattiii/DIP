"""Select compatible tomato/potato classes and build duplicate-safe stratified splits."""

from __future__ import annotations

import argparse
import datetime
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config, resolve_path, save_class_config


PLANTDOC_TO_CANONICAL = {
    "potato_leaf_early_blight": "Potato_Early_blight",
    "potato_leaf_late_blight": "Potato_Late_blight",
    "tomato_leaf": "Tomato_healthy",
    "tomato_early_blight_leaf": "Tomato_Early_blight",
    "tomato_septoria_leaf_spot": "Tomato_Septoria_leaf_spot",
    "tomato_leaf_bacterial_spot": "Tomato_Bacterial_spot",
    "tomato_leaf_late_blight": "Tomato_Late_blight",
    "tomato_leaf_mosaic_virus": "Tomato_Tomato_mosaic_virus",
    "tomato_leaf_yellow_virus": "Tomato_Tomato_Yellow_Leaf_Curl_Virus",
    "tomato_mold_leaf": "Tomato_Leaf_Mold",
    "tomato_two_spotted_spider_mites_leaf": "Tomato_Spider_mites_Two-spotted_spider_mite",
    "apple_scab_leaf": "Apple_Apple_scab",
    "apple_rust_leaf": "Apple_Cedar_apple_rust",
    "apple_leaf": "Apple_healthy",
    "bell_pepper_leaf_spot": "Pepper,_bell_Bacterial_spot",
    "bell_pepper_leaf": "Pepper,_bell_healthy",
    "squash_powdery_mildew_leaf": "Squash_Powdery_mildew",
}


def normalize_crop_disease_label(raw_label: str) -> str:
    """Normalize folder names across PlantVillage / PlantDoc variants into canonical names."""
    cleaned = raw_label.strip()
    cleaned = cleaned.replace("___", "__").replace(" ", "_")
    cleaned = re.sub(r"_+", "_", cleaned)
    lookup = cleaned.lower()
    if lookup in PLANTDOC_TO_CANONICAL:
        return PLANTDOC_TO_CANONICAL[lookup]
    return cleaned


def is_target_crop_label(
    raw_label: str,
    target_crops: tuple[str, ...] = ("tomato", "potato", "apple", "pepper,_bell", "bell_pepper", "squash"),
) -> bool:
    """Check whether a class label belongs to selected target crops (20-class scope)."""
    lowered = raw_label.lower()
    return any(crop in lowered for crop in target_crops)


def _hamming_hex(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 64
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def assign_duplicate_groups(df: pd.DataFrame, max_dhash_distance: int = 4) -> list[str]:
    """Assign shared group_id to exact duplicates and near-duplicates to prevent split leakage."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # 1. Exact SHA-256 duplicates
    hash_seen: dict[str, int] = {}
    for idx, fhash in enumerate(df["file_hash"].astype(str).tolist()):
        if fhash in hash_seen:
            union(idx, hash_seen[fhash])
        else:
            hash_seen[fhash] = idx

    # 2. Near-duplicate dHash within same class (keeps runtime O(N_c^2) practical for class subsets)
    dhashes = df["dhash"].astype(str).tolist()
    labels = df["canonical_label"].astype(str).tolist()
    by_label: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_label.setdefault(lbl, []).append(idx)

    for indices in by_label.values():
        if len(indices) > 2500:
            # Exact dhash grouping for very large classes
            d_seen: dict[str, int] = {}
            for idx in indices:
                dh = dhashes[idx]
                if dh and dh in d_seen:
                    union(idx, d_seen[dh])
                elif dh:
                    d_seen[dh] = idx
        else:
            for i_pos in range(len(indices)):
                i_idx = indices[i_pos]
                dh1 = dhashes[i_idx]
                if not dh1:
                    continue
                for j_pos in range(i_pos + 1, len(indices)):
                    j_idx = indices[j_pos]
                    if _hamming_hex(dh1, dhashes[j_idx]) <= max_dhash_distance:
                        union(i_idx, j_idx)

    return [f"grp_{find(i)}" for i in range(n)]


def prepare_dataset_splits(
    inspection_csv: Path,
    splits_dir: Path,
    class_config_path: Path,
    min_samples_per_class: int = 20,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict:
    """Filter compatible Tomato/Potato classes, save class_config.json, and write split manifests."""
    if not inspection_csv.exists():
        raise FileNotFoundError(
            f"Inspection CSV not found: {inspection_csv}. Run `python training/inspect_dataset.py` first."
        )

    df = pd.read_csv(inspection_csv)
    if df.empty:
        raise ValueError("Inspection CSV is empty. Supply raw dataset images and re-run inspect_dataset.py.")

    readable_df = df[df["readable"] == True].copy()  # noqa: E712
    readable_df["canonical_label"] = readable_df["class_label"].map(normalize_crop_disease_label)

    # Separate PlantVillage (primary training source) and PlantDoc (varied-background evaluation)
    pv_df = readable_df[readable_df["dataset_source"] == "plantvillage"].copy()
    pd_df = readable_df[readable_df["dataset_source"] == "plantdoc"].copy()

    primary_df = pv_df if not pv_df.empty else readable_df.copy()

    excluded: dict[str, str] = {}
    selected_rows = []
    for raw_lbl, grp in primary_df.groupby("class_label"):
        if not is_target_crop_label(str(raw_lbl)):
            excluded[str(raw_lbl)] = "Outside Tomato/Potato prototype scope."
            continue
        if len(grp) < min_samples_per_class:
            excluded[str(raw_lbl)] = f"Insufficient samples ({len(grp)} < {min_samples_per_class})."
            continue
        selected_rows.append(grp)

    if not selected_rows:
        raise ValueError(
            "No compatible Tomato/Potato classes met the minimum sample threshold. "
            f"Excluded: {excluded}"
        )

    filtered_df = pd.concat(selected_rows, ignore_index=True)
    # Deduplicate exact identical SHA-256 paths within the split candidate pool, preserving one representative
    filtered_df = filtered_df.drop_duplicates(subset=["file_hash"], keep="first").reset_index(drop=True)
    filtered_df["group_id"] = assign_duplicate_groups(filtered_df)

    classes = sorted(filtered_df["canonical_label"].unique().tolist())
    class_to_index = {c: i for i, c in enumerate(classes)}
    index_to_class = {str(i): c for i, c in enumerate(classes)}

    source_mapping = {}
    for _, row in filtered_df[["dataset_source", "class_label", "canonical_label"]].drop_duplicates().iterrows():
        source_mapping[f"{row['dataset_source']}:{row['class_label']}"] = row["canonical_label"]

    class_cfg = {
        "inspected": True,
        "selection_date": datetime.datetime.now().isoformat(timespec="seconds"),
        "notes": "Generated from actual inspected dataset directories via training/prepare_dataset.py.",
        "target_crops": ["Tomato", "Potato", "Apple", "Pepper,_bell", "Squash"],
        "classes": classes,
        "class_to_index": class_to_index,
        "index_to_class": index_to_class,
        "source_label_mapping": source_mapping,
        "excluded_classes": excluded,
    }
    save_class_config(class_cfg, class_config_path)

    # Group-aware stratified split: first separate test (15%), then split train/val from remaining 85%.
    y = filtered_df["canonical_label"].map(class_to_index).to_numpy()
    groups = filtered_df["group_id"].to_numpy()

    n_groups = len(set(groups))
    if n_groups >= 10 and abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        # Use StratifiedGroupKFold approximation for clean group isolation
        n_splits_test = max(2, int(round(1.0 / test_ratio)))
        sgkf_test = StratifiedGroupKFold(n_splits=n_splits_test, shuffle=True, random_state=seed)
        trainval_idx, test_idx = next(sgkf_test.split(filtered_df, y, groups))

        trainval_df = filtered_df.iloc[trainval_idx].reset_index(drop=True)
        test_df = filtered_df.iloc[test_idx].reset_index(drop=True)

        val_share = val_ratio / (train_ratio + val_ratio)
        n_splits_val = max(2, int(round(1.0 / val_share)))
        sgkf_val = StratifiedGroupKFold(n_splits=n_splits_val, shuffle=True, random_state=seed)
        y_tv = trainval_df["canonical_label"].map(class_to_index).to_numpy()
        g_tv = trainval_df["group_id"].to_numpy()
        tr_idx, val_idx = next(sgkf_val.split(trainval_df, y_tv, g_tv))

        train_df = trainval_df.iloc[tr_idx].reset_index(drop=True)
        val_df = trainval_df.iloc[val_idx].reset_index(drop=True)
    else:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
        trainval_idx, test_idx = next(sss1.split(filtered_df, y))
        trainval_df = filtered_df.iloc[trainval_idx].reset_index(drop=True)
        test_df = filtered_df.iloc[test_idx].reset_index(drop=True)
        val_share = val_ratio / (train_ratio + val_ratio)
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_share, random_state=seed)
        y_tv = trainval_df["canonical_label"].map(class_to_index).to_numpy()
        tr_idx, val_idx = next(sss2.split(trainval_df, y_tv))
        train_df = trainval_df.iloc[tr_idx].reset_index(drop=True)
        val_df = trainval_df.iloc[val_idx].reset_index(drop=True)

    splits_dir.mkdir(parents=True, exist_ok=True)
    manifests = {}
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        out = pd.DataFrame(
            {
                "image_path": split_df["image_path"],
                "class_label": split_df["canonical_label"],
                "split": split_name,
                "dataset_source": split_df["dataset_source"],
                "group_id": split_df["group_id"],
            }
        )
        out_path = splits_dir / f"{split_name}_manifest.csv"
        out.to_csv(out_path, index=False)
        manifests[split_name] = str(out_path)

    # Keep PlantDoc separate for cross-domain evaluation where canonical labels match.
    if not pd_df.empty:
        compat_pd = pd_df[pd_df["canonical_label"].isin(classes)].copy()
        if not compat_pd.empty:
            pd_out = pd.DataFrame(
                {
                    "image_path": compat_pd["image_path"],
                    "class_label": compat_pd["canonical_label"],
                    "split": "plantdoc_eval",
                    "dataset_source": compat_pd["dataset_source"],
                    "group_id": compat_pd["file_hash"],
                }
            )
            pd_path = splits_dir / "plantdoc_eval_manifest.csv"
            pd_out.to_csv(pd_path, index=False)
            manifests["plantdoc_eval"] = str(pd_path)

    summary = {
        "classes": classes,
        "train_count": len(train_df),
        "val_count": len(val_df),
        "test_count": len(test_df),
        "manifests": manifests,
        "excluded_classes": excluded,
    }
    print("Dataset preparation complete:")
    print(f"  Selected classes ({len(classes)}): {classes}")
    print(f"  Splits -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")
    return summary


def main() -> int:
    cfg = load_config()
    paths = cfg.get("paths", {})
    tr_cfg = cfg.get("training", {})

    parser = argparse.ArgumentParser(description="Prepare class configuration and train/val/test manifests.")
    parser.add_argument("--inspection-csv", default=str(resolve_path(paths.get("evaluation_dir", "outputs/evaluation")) / "dataset_inspection.csv"))
    parser.add_argument("--splits-dir", default=str(resolve_path(paths.get("splits_dir", "data/splits"))))
    parser.add_argument("--class-config", default=str(resolve_path(paths.get("class_config_path", "config/class_config.json"))))
    parser.add_argument("--min-samples", type=int, default=20)
    args = parser.parse_args()

    prepare_dataset_splits(
        inspection_csv=Path(args.inspection_csv),
        splits_dir=Path(args.splits_dir),
        class_config_path=Path(args.class_config),
        min_samples_per_class=args.min_samples,
        seed=int(tr_cfg.get("seed", 42)),
        train_ratio=float(tr_cfg.get("train_ratio", 0.70)),
        val_ratio=float(tr_cfg.get("val_ratio", 0.15)),
        test_ratio=float(tr_cfg.get("test_ratio", 0.15)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
