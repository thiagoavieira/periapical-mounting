"""Readers for the released held-out files (results/heldout and results/splits)."""
from pathlib import Path

import numpy as np
import pandas as pd

from periapical_mounting import paths
from periapical_mounting.constants import SLOTS


def predictions(variant: str = "region", seed: int = 0, results: Path | None = None) -> pd.DataFrame:
    """Held-out predictions: image_id, group_id, y_true, y_pred."""
    base = results or paths.results_dir()
    return pd.read_csv(base / "heldout" / f"predictions_{variant}_seed{seed}.csv")


def probabilities(variant: str = "region", results: Path | None = None) -> pd.DataFrame:
    """Held-out softmax probabilities of the seed-0 model, one column per slot."""
    base = results or paths.results_dir()
    frame = pd.read_csv(base / "heldout" / f"probabilities_{variant}_seed0.csv", dtype={c: np.float32 for c in SLOTS})
    return frame


def images(task: str = "region", results: Path | None = None) -> pd.DataFrame:
    """Neutral listing of every image of the split (partition, group, patient, adequacy)."""
    base = results or paths.results_dir()
    return pd.read_csv(base / "splits" / f"{task}_images.csv")
