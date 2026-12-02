"""Grad-CAM overlays of a held-out run, for a visual check of what the classifier attends to.

For each region it saves at least n correct and n wrong predictions. The target is the true
class, so overlays of wrong predictions show the evidence for the region that was missed.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image

from periapical_mounting import paths
from periapical_mounting.config import load_config
from periapical_mounting.constants import IMAGENET_MEAN, IMAGENET_STD
from periapical_mounting.data import letterbox, read_csv


def target_layers(model, arch: str):
    """Last spatial stage of the backbone (CoAtNet: last convolutional stage)."""
    name = arch.lower()
    if "efficientnet" in name or name.startswith("effnet"):
        return [model.blocks[-1]]
    if "convnext" in name:
        return [model.stages[-1]]
    if "coatnet" in name and hasattr(model, "stages"):
        return [model.stages[1]]
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    return [convs[-1]]


def load_pair(path: Path, size: int):
    rgb = np.asarray(letterbox(Image.open(path).convert("RGB"), size), dtype=np.float32) / 255.0
    x = (torch.from_numpy(rgb).permute(2, 0, 1) - torch.tensor(IMAGENET_MEAN).view(3, 1, 1)) \
        / torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return rgb, x.unsqueeze(0)


def run(run_dir: Path, n: int = 3, config: str = "region") -> str:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cfg = load_config(config)
    meta = json.loads((run_dir / "run_config.json").read_text())
    arch, spec = meta["spec"]["arch"], meta["model"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(spec["timm_id"], pretrained=False, num_classes=len(cfg.classes))
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    model.to(device).eval()
    cam = GradCAM(model=model, target_layers=target_layers(model, arch))

    out_root = run_dir / "gradcam"
    counts = defaultdict(lambda: {"success": 0, "failure": 0})
    index = []
    for r in read_csv(paths.splits_dir() / "test.csv"):
        truth = cfg.class_index[r[cfg.label_column]]
        rgb, x = load_pair(paths.data_root() / r["path"], spec["input_size"])
        x = x.to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).squeeze(0).cpu().numpy()
        pred = int(probs.argmax())
        kind = "success" if pred == truth else "failure"
        name = r[cfg.label_column]
        if counts[name][kind] >= n:
            continue
        gray = cam(input_tensor=x, targets=[ClassifierOutputTarget(truth)])[0]
        overlay = show_cam_on_image(rgb, gray, use_rgb=True, image_weight=0.55)
        folder = out_root / name / kind
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / f"{Path(r['path']).stem}__true-{name}__pred-{cfg.classes[pred]}.png"
        Image.fromarray(overlay).save(file)
        counts[name][kind] += 1
        index.append({"class": name, "kind": kind, "path": r["path"], "pred": cfg.classes[pred],
                      "p_pred": round(float(probs[pred]), 4), "p_true": round(float(probs[truth]), 4)})
    with open(out_root / "gradcam_index.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["class", "kind", "path", "pred", "p_pred", "p_true"])
        writer.writeheader()
        writer.writerows(index)
    short = [c for c in cfg.classes if min(counts[c].values()) < n]
    return f"{len(index)} overlays in {out_root}; classes with fewer than {n} per kind: {short or 'none'}"
