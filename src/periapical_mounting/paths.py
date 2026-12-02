"""Locations of data and outputs, read from environment variables.

Nothing in the package assumes a fixed directory. Every path has an environment variable and,
when it makes sense, a default relative to the repository root.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: Path | None = None) -> Path:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    if default is None:
        raise SystemExit(f"Set the {name} environment variable (see docs/DATA.md).")
    return default


def results_dir() -> Path:
    """Exported results that the analyses read (RESULTS_DIR, default results/)."""
    return _env("RESULTS_DIR", REPO_ROOT / "results")


def experiments_dir() -> Path:
    """Where training runs are written (EXPERIMENTS_DIR, default experiments/)."""
    return _env("EXPERIMENTS_DIR", REPO_ROOT / "experiments")


def splits_dir() -> Path:
    """Split files written by `split` and read by training (SPLITS_DIR)."""
    return _env("SPLITS_DIR", experiments_dir() / "splits")


def data_root() -> Path:
    """Root of the radiograph folders, one sub-folder per region (DATA_ROOT)."""
    return _env("DATA_ROOT")


def manifest_path() -> Path:
    """CSV listing every radiograph, see docs/DATA.md (MANIFEST_CSV)."""
    return _env("MANIFEST_CSV")


def neardup_path() -> Path | None:
    """Optional CSV of near-duplicate pairs (NEARDUP_CSV)."""
    value = os.environ.get("NEARDUP_CSV")
    return Path(value).expanduser() if value else None


def checkpoint_path() -> Path:
    """Weights of the evaluated model (CHECKPOINT)."""
    return _env("CHECKPOINT")


def onnx_path() -> Path:
    """Exported ONNX model used by the serving checks (ONNX_MODEL)."""
    return _env("ONNX_MODEL")


def pilot_images_dir() -> Path:
    """Folder with one <image_id>.jpg per pilot image (PILOT_IMAGES_DIR)."""
    return _env("PILOT_IMAGES_DIR")


def figures_dir() -> Path:
    """Output folder of the figures (FIGURES_DIR, default results/figures)."""
    return _env("FIGURES_DIR", results_dir() / "figures")
