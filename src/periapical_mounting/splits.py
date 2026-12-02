"""Leakage-safe split: patient groups, near-duplicate merging, held-out set and grouped folds.

Radiographs of one patient, and radiographs whose perceptual hashes are near-identical, share a
group and never fall on both sides of a split. The held-out set keeps the natural class
distribution and is a share of whole groups. The remaining pool is cut into stratified grouped
folds. Training sets are balanced per fold at training time, validation sets are never touched,
so nothing is discarded from the evaluation.
"""
import csv
import json
from collections import Counter
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from periapical_mounting.config import Config
from periapical_mounting.data import read_csv

COLUMNS = ["path", "area", "adequacy", "patient", "group"]


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def build_groups(rows, neardup_csv: Path | None, hamming: int):
    """Map each patient to a group id, merging patients linked by a near-duplicate pair."""
    uf = UnionFind()
    for r in rows:
        uf.find(r["patient"])
    merged = 0
    if neardup_csv and Path(neardup_csv).exists():
        for d in read_csv(neardup_csv):
            if int(d["dist"]) <= hamming and uf.find(d["pat_i"]) != uf.find(d["pat_j"]):
                uf.union(d["pat_i"], d["pat_j"])
                merged += 1
    return {r["patient"]: uf.find(r["patient"]) for r in rows}, merged


def _write_rows(path, rows, extra=()):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(COLUMNS + list(extra))
        for r in rows:
            writer.writerow([r[c] for c in COLUMNS] + [r[c] for c in extra])


def make_split(manifest: Path, out_dir: Path, cfg: Config, neardup_csv: Path | None = None) -> dict:
    """Write cv_set.csv, test.csv, folds.json, split_manifest.csv and split_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    label = cfg.label_column
    rows = [r for r in read_csv(manifest) if r[label] in cfg.class_index]
    group_of, merged = build_groups(rows, neardup_csv, cfg.neardup_hamming)
    for r in rows:
        r["group"] = group_of[r["patient"]]

    y = [r[label] for r in rows]
    groups = [r["group"] for r in rows]
    n_outer = max(2, round(1 / cfg.test_frac))
    outer = StratifiedGroupKFold(n_splits=n_outer, shuffle=True, random_state=cfg.seed)
    cv_idx, test_idx = next(iter(outer.split(rows, y, groups)))
    cv_set = [rows[i] for i in cv_idx]
    test_set = [rows[i] for i in test_idx]
    assert not {r["group"] for r in cv_set} & {r["group"] for r in test_set}, "group in both pools"

    y_cv = [r[label] for r in cv_set]
    g_cv = [r["group"] for r in cv_set]
    inner = StratifiedGroupKFold(n_splits=cfg.folds, shuffle=True, random_state=cfg.seed)
    folds = {}
    for k, (train, val) in enumerate(inner.split(cv_set, y_cv, g_cv)):
        assert not {g_cv[i] for i in train} & {g_cv[i] for i in val}, f"group in both sides of fold {k}"
        folds[str(k)] = {"train": train.tolist(), "val": val.tolist()}

    _write_rows(out_dir / "cv_set.csv", cv_set)
    _write_rows(out_dir / "test.csv", test_set)
    (out_dir / "folds.json").write_text(json.dumps(folds))
    _write_rows(out_dir / "split_manifest.csv",
                [{**r, "partition": "cv"} for r in cv_set] + [{**r, "partition": "test"} for r in test_set],
                extra=["partition"])

    summary = {
        "task": cfg.task, "folds": cfg.folds, "seed": cfg.seed, "test_frac": cfg.test_frac,
        "neardup_hamming": cfg.neardup_hamming, "neardup_pairs_merged": merged,
        "n_total": len(rows), "n_cv": len(cv_set), "n_test": len(test_set),
        "cv_class_counts": dict(Counter(y_cv)),
        "test_class_counts": dict(Counter(r[label] for r in test_set)),
        "fold_val_sizes": {k: len(v["val"]) for k, v in folds.items()},
        "fold_train_sizes": {k: len(v["train"]) for k, v in folds.items()},
        "balance_train": cfg.balance_train, "classes": cfg.classes,
    }
    (out_dir / "split_summary.json").write_text(json.dumps(summary, indent=2))
    return summary
