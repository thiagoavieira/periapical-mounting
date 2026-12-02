"""Train one run: a cross-validation fold or a held-out run.

cv    trains on the balanced training part of a fold and validates on the full fold validation set.
test  trains on the balanced cross-validation pool, keeps an internal validation set for early
      stopping and scores the held-out set.

Each run directory gets run_config.json, files_used.json, training_log.csv, metrics.json,
confusion_matrix.csv, val_predictions.csv and, for held-out runs, test_predictions.csv,
test_confusion_matrix.csv and model.pt.
"""
import csv
import json
import math
import sys
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader

from periapical_mounting import paths
from periapical_mounting.config import Config
from periapical_mounting.data import RegionDataset, read_csv
from periapical_mounting.model import build_model


@dataclass
class RunSpec:
    mode: str                 # "cv" or "test"
    arch: str
    aug: str                  # "aug" or "noaug"
    run_id: str
    run_dir: Path
    fold: int = -1
    seed: int = 0
    batch: int | None = None
    lr: float | None = None
    epochs: int | None = None
    patience: int | None = None
    val_grouped: bool | None = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _seed_worker(_):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_loader(dataset, batch, shuffle, seed, workers):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, worker_init_fn=_seed_worker, generator=g)


def balance_train(rows, cfg: Config, seed: int):
    """Undersample every class to the size of the smallest one (region task only)."""
    if cfg.balance_train != "undersample_min":
        return rows
    by_class = defaultdict(list)
    for r in rows:
        by_class[r[cfg.label_column]].append(r)
    n = min(len(by_class.get(c, [])) for c in cfg.classes)
    if n == 0:
        return rows
    rng = random.Random(seed)
    out = []
    for c in cfg.classes:
        pool = by_class[c][:]
        rng.shuffle(pool)
        out.extend(pool[:n])
    rng.shuffle(out)
    return out


def split_internal_validation(pool, cfg: Config, seed: int, grouped: bool):
    """Hold out about a tenth of the pool for early stopping; returns (train_rows, val_rows)."""
    rng = random.Random(seed)
    n_val = max(len(cfg.classes) * 3, len(pool) // 10)
    if not grouped:
        pool = pool[:]
        rng.shuffle(pool)
        return balance_train(pool[n_val:], cfg, seed), pool[:n_val]
    sizes = Counter(r["group"] for r in pool)
    ids = sorted(sizes)
    rng.shuffle(ids)
    chosen, total = set(), 0
    for g in ids:
        if total >= n_val:
            break
        chosen.add(g)
        total += sizes[g]
    val = [r for r in pool if r["group"] in chosen]
    train = balance_train([r for r in pool if r["group"] not in chosen], cfg, seed)
    return train, val


def compute_metrics(y_true, y_pred, classes):
    labels = list(range(len(classes)))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {classes[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i])}
                      for i in labels},
    }


def cosine_warmup(optimizer, warmup: int, total: int):
    def factor(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, total - warmup)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _to_device(x, device, cfg: Config):
    fmt = torch.channels_last if cfg.channels_last else torch.contiguous_format
    return x.to(device, memory_format=fmt)


@torch.no_grad()
def evaluate(model, loader, device, criterion, cfg: Config):
    model.eval()
    ys, ps, loss_sum, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = _to_device(x, device, cfg), y.to(device)
        with torch.amp.autocast("cuda", enabled=cfg.amp):
            out = model(x)
            loss_sum += criterion(out, y).item() * x.size(0)
        n += x.size(0)
        ps.extend(out.argmax(1).cpu().tolist())
        ys.extend(y.cpu().tolist())
    return ys, ps, loss_sum / max(n, 1)


def train_loop(model, train_loader, val_loader, device, run_dir: Path, cfg: Config, spec: RunSpec, criterion):
    lr = spec.lr or cfg.lr
    epochs = spec.epochs or cfg.epochs
    patience = spec.patience or cfg.patience
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    scheduler = cosine_warmup(optimizer, cfg.warmup_epochs, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp)

    columns = (["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_balacc", "val_macro_f1",
                "lr", "epoch_time_s"] + [f"val_f1_{c}" for c in cfg.classes])
    log_path = run_dir / "training_log.csv"
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(columns)

    best_f1, best_state, best_metrics, best_epoch, best_val, stale = -1.0, None, None, -1, None, 0
    started = time.time()
    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        ys, ps, loss_sum, n = [], [], 0.0, 0
        for x, y in train_loader:
            x, y = _to_device(x, device, cfg), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=cfg.amp):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * x.size(0)
            n += x.size(0)
            ps.extend(out.argmax(1).detach().cpu().tolist())
            ys.extend(y.cpu().tolist())
        scheduler.step()

        vy, vp, val_loss = evaluate(model, val_loader, device, criterion, cfg)
        vm = compute_metrics(vy, vp, cfg.classes)
        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(
                [epoch, f"{loss_sum / max(n, 1):.4f}", f"{accuracy_score(ys, ps):.4f}", f"{val_loss:.4f}",
                 f"{vm['accuracy']:.4f}", f"{vm['balanced_accuracy']:.4f}", f"{vm['macro_f1']:.4f}",
                 f"{optimizer.param_groups[0]['lr']:.2e}", f"{time.time() - t0:.2f}"]
                + [f"{vm['per_class'][c]['f1']:.4f}" for c in cfg.classes])

        if vm["macro_f1"] > best_f1:
            best_f1, best_metrics, best_epoch, stale = vm["macro_f1"], vm, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val = (vy, vp)
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return best_metrics, best_f1, best_epoch, best_val, round(time.time() - started)


def _write_confusion(path: Path, y_true, y_pred, classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([""] + classes)
        for name, row in zip(classes, cm.tolist()):
            writer.writerow([name] + row)


def _write_predictions(path: Path, rows, y_true, y_pred, classes):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["path", "patient", "y_true", "y_pred"])
        for r, t, p in zip(rows, y_true, y_pred):
            writer.writerow([r["path"], r["patient"], classes[t], classes[p]])


def run(cfg: Config, spec: RunSpec) -> dict:
    run_dir = Path(spec.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(spec.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_spec = cfg.models[spec.arch]
    splits = paths.splits_dir()
    root = paths.data_root()
    grouped = cfg.val_grouped if spec.val_grouped is None else spec.val_grouped

    cv_set = read_csv(splits / "cv_set.csv")
    if spec.mode == "cv":
        fold = json.loads((splits / "folds.json").read_text())[str(spec.fold)]
        val_rows = [cv_set[i] for i in fold["val"]]
        train_rows = balance_train([cv_set[i] for i in fold["train"]], cfg, spec.seed)
    else:
        train_rows, val_rows = split_internal_validation(cv_set, cfg, spec.seed, grouped)

    provenance = {"spec": asdict(spec) | {"run_dir": str(run_dir)}, "model": asdict(model_spec),
                  "val_grouped": grouped, "python": sys.version.split()[0],
                  "torch": torch.__version__, "timm": timm.__version__}
    (run_dir / "run_config.json").write_text(json.dumps(provenance, indent=2, default=str))
    files_used = {"train": train_rows, "val": val_rows}

    def dataset(rows, augment):
        return RegionDataset(rows, root, cfg.label_column, cfg.class_index, model_spec.input_size, augment)

    weight = None
    if cfg.class_weights:
        counts = Counter(r[cfg.label_column] for r in train_rows)
        w = [len(train_rows) / (len(cfg.classes) * counts.get(c, 1)) for c in cfg.classes]
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)

    batch = spec.batch or model_spec.batch_size
    while True:
        try:
            train_loader = make_loader(dataset(train_rows, spec.aug == "aug"), batch, True, spec.seed, cfg.workers)
            val_loader = make_loader(dataset(val_rows, False), batch, False, spec.seed, cfg.workers)
            model = build_model(cfg, spec.arch).to(device)
            best_metrics, best_f1, best_epoch, best_val, total_s = train_loop(
                model, train_loader, val_loader, device, run_dir, cfg, spec, criterion)
            break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch <= 2:
                raise
            batch //= 2

    vy, vp = best_val
    _write_confusion(run_dir / "confusion_matrix.csv", vy, vp, cfg.classes)
    _write_predictions(run_dir / "val_predictions.csv", val_rows, vy, vp, cfg.classes)

    result = {"run_id": spec.run_id, "mode": spec.mode, "arch": spec.arch, "aug": spec.aug,
              "fold": spec.fold, "seed": spec.seed, "batch_size": batch, "val_grouped": grouped,
              "best_val_macro_f1": best_f1, "best_epoch": best_epoch, "total_train_s": total_s,
              "val_metrics": best_metrics, "n_train": len(train_rows), "n_val": len(val_rows)}

    if spec.mode == "test":
        test_rows = read_csv(splits / "test.csv")
        files_used["test"] = test_rows
        test_loader = make_loader(dataset(test_rows, False), batch, False, spec.seed, cfg.workers)
        ty, tp, _ = evaluate(model, test_loader, device, criterion, cfg)
        result["test_metrics"] = compute_metrics(ty, tp, cfg.classes)
        _write_confusion(run_dir / "test_confusion_matrix.csv", ty, tp, cfg.classes)
        _write_predictions(run_dir / "test_predictions.csv", test_rows, ty, tp, cfg.classes)
        torch.save(model.state_dict(), run_dir / "model.pt")

    (run_dir / "files_used.json").write_text(json.dumps(files_used))
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    return result
