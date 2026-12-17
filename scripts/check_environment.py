"""Verify Python and package environment for PlantGuard."""

from __future__ import annotations

import importlib
import platform
import shutil
import sys
from pathlib import Path


MANDATORY_PACKAGES = [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("tensorflow", "tensorflow"),
    ("streamlit", "streamlit"),
    ("sklearn", "scikit-learn"),
    ("PIL", "Pillow"),
    ("yaml", "PyYAML"),
    ("pytest", "pytest"),
]

OPTIONAL_PACKAGES = [
    ("fpdf", "fpdf2"),
]


def check_environment() -> int:
    """Print environment diagnostics and return 0 if all mandatory packages work."""
    print("=" * 60)
    print("PlantGuard Environment Verification")
    print("=" * 60)
    print(f"OS            : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python        : {sys.version.split()[0]} ({sys.executable})")

    disk_usage = shutil.disk_usage(Path.cwd())
    free_gb = disk_usage.free / (1024**3)
    print(f"Disk Free     : {free_gb:.2f} GB at {Path.cwd()}")
    print("-" * 60)

    failures: list[str] = []
    tf_module = None

    for import_name, pip_name in MANDATORY_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"[PASS] {pip_name:<18} version={version}")
            if import_name == "tensorflow":
                tf_module = mod
        except Exception as exc:
            print(f"[FAIL] {pip_name:<18} error={exc}")
            failures.append(pip_name)

    for import_name, pip_name in OPTIONAL_PACKAGES:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            print(f"[PASS] {pip_name:<18} version={version} (PDF export)")
        except Exception as exc:
            print(f"[WARN] {pip_name:<18} missing ({exc}) - HTML fallback will be used if unavailable")

    print("-" * 60)
    if tf_module is not None:
        try:
            cpus = tf_module.config.list_physical_devices("CPU")
            gpus = tf_module.config.list_physical_devices("GPU")
            print(f"TensorFlow CPUs: {len(cpus)} {[d.name for d in cpus]}")
            print(f"TensorFlow GPUs: {len(gpus)} {[d.name for d in gpus]}")
            if not gpus:
                print("Note: No GPU detected. CPU execution is supported (training will take longer).")
        except Exception as exc:
            print(f"[WARN] Could not query TensorFlow devices: {exc}")

    print("=" * 60)
    if failures:
        print(f"RESULT: FAILED (missing/broken mandatory packages: {', '.join(failures)})")
        return 1
    print("RESULT: PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(check_environment())
