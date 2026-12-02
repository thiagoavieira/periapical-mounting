"""Image loading and transforms.

Images are letterboxed to a square, never stretched, because distorting the anatomy hurts the
identification of the region. The augmentation recipe has no flip and no rotation: a horizontal
flip swaps right and left slots and a rotation swaps maxilla and mandible.
"""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from periapical_mounting.constants import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
_STD = np.array(IMAGENET_STD, dtype=np.float32)


def read_csv(path: Path | str) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def letterbox(image: Image.Image, size: int) -> Image.Image:
    """Pad to a square with black borders, then resize."""
    w, h = image.size
    if w != h:
        side = max(w, h)
        image = ImageOps.pad(image, (side, side), color=0, centering=(0.5, 0.5))
    return image.resize((size, size), Image.BILINEAR)


def preprocess(path: Path | str, size: int = 224) -> np.ndarray:
    """Serving-time preprocessing: letterbox, ImageNet normalization, CHW float32."""
    image = letterbox(Image.open(path).convert("RGB"), size)
    x = np.asarray(image, dtype=np.float32) / 255.0
    return ((x - _MEAN) / _STD).transpose(2, 0, 1)


class Letterbox:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return letterbox(image, self.size)


def build_transforms(input_size: int, augment: bool):
    import torchvision.transforms as T

    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not augment:
        return T.Compose([Letterbox(input_size), T.ToTensor(), norm])
    return T.Compose([
        Letterbox(input_size),
        T.RandomResizedCrop(input_size, scale=(0.9, 1.0), ratio=(0.95, 1.05)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
        T.RandomAutocontrast(p=0.2),
        T.ToTensor(),
        norm,
    ])


class RegionDataset:
    """(image, label index) pairs read from <root>/<row["path"]>."""

    def __init__(self, rows, root, label_column, class_index, input_size, augment):
        self.items = [(Path(root) / r["path"], class_index[r[label_column]]) for r in rows]
        self.transform = build_transforms(input_size, augment)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label
