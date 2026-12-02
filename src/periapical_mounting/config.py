"""Experiment configuration loaded from a YAML file in configs/."""
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from periapical_mounting.constants import SLOTS
from periapical_mounting.paths import REPO_ROOT


@dataclass(frozen=True)
class ModelSpec:
    timm_id: str
    input_size: int
    batch_size: int
    params_m: float


@dataclass(frozen=True)
class Config:
    task: str
    label_column: str
    classes: list[str]
    models: dict[str, ModelSpec]
    folds: int
    seed: int
    seeds: list[int]
    test_frac: float
    neardup_hamming: int
    balance_train: str
    class_weights: bool
    lr: float
    weight_decay: float
    epochs: int
    patience: int
    warmup_epochs: int
    label_smoothing: float
    drop_path: float
    workers: int
    amp: bool
    channels_last: bool
    val_grouped: bool
    extra: dict = field(default_factory=dict)

    @property
    def class_index(self) -> dict[str, int]:
        return {c: i for i, c in enumerate(self.classes)}


def load_config(name_or_path: str = "region") -> Config:
    """Load configs/<name>.yaml, or an explicit path to a YAML file."""
    path = Path(name_or_path)
    if not path.suffix:
        path = REPO_ROOT / "configs" / f"{name_or_path}.yaml"
    raw = yaml.safe_load(path.read_text())
    models = {k: ModelSpec(v["timm_id"], v["input_size"], v["batch_size"], v["params_m"])
              for k, v in raw["models"].items()}
    classes = raw.get("classes") or SLOTS
    train, split = raw["training"], raw["split"]
    return Config(
        task=raw["task"], label_column=raw["label_column"], classes=list(classes), models=models,
        folds=split["folds"], seed=split["seed"], seeds=list(split["seeds"]),
        test_frac=split["test_frac"], neardup_hamming=split["neardup_hamming"],
        balance_train=split["balance_train"], class_weights=split["class_weights"],
        lr=train["lr"], weight_decay=train["weight_decay"], epochs=train["epochs"],
        patience=train["patience"], warmup_epochs=train["warmup_epochs"],
        label_smoothing=train["label_smoothing"], drop_path=train["drop_path"],
        workers=train["workers"], amp=train["amp"], channels_last=train["channels_last"],
        val_grouped=train["val_grouped"],
    )
