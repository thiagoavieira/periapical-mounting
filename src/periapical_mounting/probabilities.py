"""Softmax probabilities of a trained checkpoint for a list of images, written as a CSV."""
from pathlib import Path

import numpy as np

from periapical_mounting.config import load_config
from periapical_mounting.data import preprocess, read_csv


def compute(rows_csv: Path, root: Path, checkpoint: Path, out: Path, arch: str = "convnext_tiny",
            config: str = "region", batch: int = 16, threads: int = 4) -> int:
    """`rows_csv` has an `image_id` column and a `path` column relative to `root`."""
    import torch

    from periapical_mounting.model import load_checkpoint

    torch.set_num_threads(threads)
    cfg = load_config(config)
    size = cfg.models[arch].input_size
    rows = read_csv(rows_csv)
    model = load_checkpoint(cfg, arch, checkpoint)
    chunks = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            x = torch.from_numpy(np.stack([preprocess(root / r["path"], size) for r in rows[i:i + batch]]))
            chunks.append(torch.softmax(model(x), dim=1).numpy())
    probs = np.concatenate(chunks)
    with open(out, "w") as fh:
        fh.write("image_id," + ",".join(cfg.classes) + "\n")
        for r, row in zip(rows, probs):
            fh.write(r["image_id"] + "," + ",".join(f"{v:.9g}" for v in row) + "\n")
    return len(rows)
