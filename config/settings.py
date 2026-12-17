"""Centralized configuration loader for PlantGuard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_CLASS_CONFIG_PATH = PROJECT_ROOT / "config" / "class_config.json"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration from disk and resolve relative paths."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg: dict[str, Any] = yaml.safe_load(fh) or {}
    return cfg


def resolve_path(relative_or_abs: str | Path, project_root: Path | None = None) -> Path:
    """Resolve a path relative to project root unless already absolute."""
    root = project_root or PROJECT_ROOT
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (root / p)


def load_class_config(class_config_path: str | Path | None = None) -> dict[str, Any]:
    """Load class configuration JSON produced after dataset inspection."""
    path = Path(class_config_path) if class_config_path else DEFAULT_CLASS_CONFIG_PATH
    if not path.exists():
        return {
            "inspected": False,
            "notes": "Dataset has not been inspected yet. Run training/inspect_dataset.py and training/prepare_dataset.py.",
            "classes": [],
            "class_to_index": {},
            "index_to_class": {},
            "excluded_classes": {},
        }
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_class_config(data: dict[str, Any], class_config_path: str | Path | None = None) -> Path:
    """Save class configuration JSON atomically."""
    path = Path(class_config_path) if class_config_path else DEFAULT_CLASS_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)
    return path


def ensure_project_directories(cfg: dict[str, Any] | None = None, project_root: Path | None = None) -> None:
    """Ensure standard project directories exist."""
    config = cfg or load_config()
    root = project_root or PROJECT_ROOT
    paths_cfg = config.get("paths", {})
    for key, rel_path in paths_cfg.items():
        if key.endswith("_dir"):
            resolve_path(rel_path, root).mkdir(parents=True, exist_ok=True)
    # Annotation subdirectories
    ann_dir = resolve_path(paths_cfg.get("annotations_dir", "data/annotations"), root)
    (ann_dir / "leaf_masks").mkdir(parents=True, exist_ok=True)
    (ann_dir / "lesion_masks").mkdir(parents=True, exist_ok=True)
