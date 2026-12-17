"""Inspect PlantVillage and PlantDoc dataset directories without modifying raw files."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config, resolve_path

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_dhash(pil_img: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) hex string for near-duplicate detection."""
    gray = pil_img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = "".join("1" if b else "0" for b in diff.flatten())
    return f"{int(bits, 2):016x}"


def scan_dataset_directory(root_dir: Path, dataset_source: str) -> list[dict]:
    """Recursively scan a dataset root where immediate/leaf parent directory represents class label."""
    records: list[dict] = []
    if not root_dir.exists():
        return records

    for file_path in sorted(root_dir.rglob("*")):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in SUPPORTED_EXTS:
            continue

        # Support either <root>/<class>/<img.jpg> or <root>/<split>/<class>/<img.jpg>
        class_label = file_path.parent.name
        file_size = file_path.stat().st_size
        file_hash = _compute_sha256(file_path)

        width, height, readable, dhash, error_msg = 0, 0, False, "", ""
        try:
            with Image.open(file_path) as img:
                img.verify()
            with Image.open(file_path) as img:
                width, height = img.size
                dhash = _compute_dhash(img)
                readable = width > 0 and height > 0
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            error_msg = str(exc)

        records.append(
            {
                "image_path": str(file_path),
                "dataset_source": dataset_source,
                "class_label": class_label,
                "width": int(width),
                "height": int(height),
                "file_size": int(file_size),
                "readable": bool(readable),
                "file_hash": file_hash,
                "dhash": dhash,
                "error": error_msg,
            }
        )
    return records


def save_class_distribution_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Save a readable horizontal bar chart of image counts per class and dataset source."""
    if df.empty:
        return
    counts = (
        df[df["readable"]]
        .groupby(["dataset_source", "class_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["dataset_source", "count"], ascending=[True, True])
    )
    if counts.empty:
        return

    labels = [f"[{r.dataset_source}] {r.class_label}" for r in counts.itertuples()]
    values = counts["count"].tolist()

    fig, ax = plt.subplots(figsize=(10, max(4.5, len(labels) * 0.35)), dpi=140)
    ax.barh(labels, values, color="#16a34a")
    ax.set_xlabel("Readable Image Count")
    ax.set_title("PlantGuard Dataset Inspection — Class Distribution")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def inspect_datasets(
    plantvillage_dir: Path,
    plantdoc_dir: Path,
    output_csv: Path,
    output_plot: Path,
) -> pd.DataFrame:
    """Inspect datasets, report duplicates/unreadable files, and save summary CSV + plot."""
    records = []
    records.extend(scan_dataset_directory(plantvillage_dir, "plantvillage"))
    records.extend(scan_dataset_directory(plantdoc_dir, "plantdoc"))

    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    if df.empty:
        print("=" * 68)
        print("No dataset images found in:")
        print(f"  - PlantVillage: {plantvillage_dir}")
        print(f"  - PlantDoc    : {plantdoc_dir}")
        print("")
        print("Manual setup instructions:")
        print("  1. Review repository terms and licenses before downloading:")
        print("     * PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset")
        print("     * PlantDoc    : https://github.com/pratikkayal/PlantDoc-Dataset")
        print("  2. Place class folders inside data/raw/plantvillage/ and/or data/raw/plantdoc/.")
        print("  3. Re-run: python training/inspect_dataset.py")
        print("=" * 68)
        empty_cols = [
            "image_path", "dataset_source", "class_label", "width",
            "height", "file_size", "readable", "file_hash", "dhash", "error",
        ]
        pd.DataFrame(columns=empty_cols).to_csv(output_csv, index=False)
        return df

    df.to_csv(output_csv, index=False)
    save_class_distribution_plot(df, output_plot)

    total = len(df)
    unreadable = int((~df["readable"]).sum())
    exact_dups = int(df.duplicated(subset=["file_hash"], keep=False).sum())
    near_dups = int(df[df["dhash"] != ""].duplicated(subset=["dhash"], keep=False).sum())

    print("=" * 68)
    print("PlantGuard Dataset Inspection Summary")
    print("=" * 68)
    print(f"Total image files scanned : {total}")
    print(f"Readable images           : {total - unreadable}")
    print(f"Unreadable/corrupt files  : {unreadable}")
    print(f"Files sharing exact SHA256: {exact_dups}")
    print(f"Files sharing exact dHash : {near_dups}")
    print("-" * 68)
    summary_table = df.groupby(["dataset_source", "class_label", "readable"]).size()
    print(summary_table.to_string())
    print("-" * 68)
    print(f"Saved inspection CSV : {output_csv}")
    print(f"Saved distribution   : {output_plot}")
    print("=" * 68)
    return df


def main() -> int:
    cfg = load_config()
    paths = cfg.get("paths", {})

    parser = argparse.ArgumentParser(description="Inspect PlantVillage and PlantDoc datasets.")
    parser.add_argument("--plantvillage-dir", default=str(resolve_path(paths.get("plantvillage_dir", "data/raw/plantvillage"))))
    parser.add_argument("--plantdoc-dir", default=str(resolve_path(paths.get("plantdoc_dir", "data/raw/plantdoc"))))
    parser.add_argument("--output-csv", default=str(resolve_path(paths.get("evaluation_dir", "outputs/evaluation")) / "dataset_inspection.csv"))
    parser.add_argument("--output-plot", default=str(resolve_path(paths.get("evaluation_dir", "outputs/evaluation")) / "class_distribution.png"))
    args = parser.parse_args()

    df = inspect_datasets(
        plantvillage_dir=Path(args.plantvillage_dir),
        plantdoc_dir=Path(args.plantdoc_dir),
        output_csv=Path(args.output_csv),
        output_plot=Path(args.output_plot),
    )
    return 0 if not df.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
