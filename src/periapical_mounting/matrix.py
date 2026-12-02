"""Run the grid of backbones, augmentation settings, folds and seeds with a resumable registry."""
import csv
import gc
import json
import os
import time
import traceback
from pathlib import Path

from periapical_mounting import paths
from periapical_mounting.config import Config
from periapical_mounting.train import RunSpec

REGISTRY_COLUMNS = ["run_id", "mode", "arch", "aug", "fold", "seed", "status", "best_epoch",
                    "best_val_macro_f1", "test_macro_f1", "total_train_s", "error"]


def build_tasks(cfg: Config, archs, augs, seeds, modes, experiments: Path, test_subdir: str = "test") -> list[RunSpec]:
    tasks = []
    for arch in archs:
        for aug in augs:
            for seed in seeds:
                if "cv" in modes:
                    for fold in range(cfg.folds):
                        rid = f"{arch}__{aug}__fold{fold}__seed{seed}"
                        tasks.append(RunSpec("cv", arch, aug, rid, experiments / "runs" / rid, fold, seed))
                if "test" in modes:
                    rid = f"{arch}__{aug}__seed{seed}"
                    tasks.append(RunSpec("test", arch, aug, rid, experiments / test_subdir / rid, -1, seed))
    return tasks


def _load_registry(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, newline="") as fh:
        return {r["run_id"]: r for r in csv.DictReader(fh)}


def _save_registry(path: Path, rows: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        for rid in sorted(rows):
            writer.writerow({k: rows[rid].get(k, "") for k in REGISTRY_COLUMNS})
    os.replace(tmp, path)


def run_matrix(cfg: Config, archs, augs, seeds, modes, max_runs: int = 0, overrides: dict | None = None,
               test_subdir: str = "test"):
    import torch

    from periapical_mounting.train import run

    experiments = paths.experiments_dir()
    experiments.mkdir(parents=True, exist_ok=True)
    registry_path = experiments / "registry.csv"
    registry = _load_registry(registry_path)
    tasks = build_tasks(cfg, archs, augs, seeds, modes, experiments, test_subdir)
    todo = [t for t in tasks if not (t.run_dir / "metrics.json").exists()]
    print(f"{len(tasks)} runs, {len(tasks) - len(todo)} already done")

    for count, spec in enumerate(todo):
        if max_runs and count >= max_runs:
            break
        for key, value in (overrides or {}).items():
            setattr(spec, key, value)
        row = {"run_id": spec.run_id, "mode": spec.mode, "arch": spec.arch, "aug": spec.aug,
               "fold": spec.fold, "seed": spec.seed}
        try:
            result = run(cfg, spec)
            row.update(status="done", best_epoch=result["best_epoch"],
                       best_val_macro_f1=round(result["best_val_macro_f1"], 4),
                       total_train_s=result["total_train_s"],
                       test_macro_f1=round(result["test_metrics"]["macro_f1"], 4) if "test_metrics" in result else "")
        except Exception as exc:  # one failed run must not stop the grid
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
        registry[spec.run_id] = row
        _save_registry(registry_path, registry)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"{spec.run_id} {row['status']} {time.strftime('%H:%M:%S')}")
    (experiments / "progress.json").write_text(json.dumps({"total": len(tasks), "pending": len(todo)}))
