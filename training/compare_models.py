"""Compare Baseline CNN and MobileNetV2 held-out test metrics side-by-side."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import load_config, resolve_path


def compare_evaluated_models(eval_dir: Path) -> pd.DataFrame:
    """Load saved *_test_metrics_summary.json files and produce a comparison CSV."""
    rows = []
    for model_tag in ("baseline_cnn", "mobilenetv2"):
        summary_file = eval_dir / f"{model_tag}_test_metrics_summary.json"
        if not summary_file.exists():
            continue
        with summary_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        rows.append(
            {
                "model_tag": model_tag,
                "model_name": data.get("model_name", model_tag),
                "num_samples": data.get("num_samples"),
                "accuracy": data.get("accuracy"),
                "macro_precision": data.get("macro_precision"),
                "macro_recall": data.get("macro_recall"),
                "macro_f1": data.get("macro_f1"),
                "weighted_f1": data.get("weighted_f1"),
                "inference_per_image_ms": data.get("inference_per_image_ms"),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        print(
            "No model evaluation summaries found in outputs/evaluation/. "
            "Run `python training/evaluate_classifier.py --model-type baseline_cnn` "
            "and/or `--model-type mobilenetv2` after training."
        )
        return df

    out_csv = eval_dir / "model_comparison.csv"
    df.to_csv(out_csv, index=False)
    print("Model Comparison Summary:")
    print(df.to_string(index=False))
    print(f"Saved comparison to {out_csv}")
    return df


if __name__ == "__main__":
    cfg = load_config()
    eval_path = resolve_path(cfg.get("paths", {}).get("evaluation_dir", "outputs/evaluation"))
    compare_evaluated_models(eval_path)
