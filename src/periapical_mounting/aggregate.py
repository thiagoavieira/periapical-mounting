"""Collect finished runs into the tables the analyses read.

`aggregate` turns experiments/runs into results/cv (per-run metrics, per-class metrics, summary and
validation curves). `export_heldout` turns held-out run folders into neutral prediction files and
tables. Image ids and group ids are numbered by position, so the released files carry no names.
"""
import csv
import json
import math
import shutil
import statistics as st
from collections import defaultdict
from pathlib import Path

from periapical_mounting.config import Config
from periapical_mounting.data import read_csv


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _t_ci(vals):
    from scipy import stats

    m = st.mean(vals)
    sd = st.stdev(vals)
    h = stats.t.ppf(0.975, len(vals) - 1) * sd / math.sqrt(len(vals))
    return m, sd, m - h, m + h


def _bootstrap_ci(vals, iters=5000, seed=0):
    import random

    rng = random.Random(seed)
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def aggregate_cv(cfg: Config, runs_dir: Path, out_dir: Path) -> None:
    """Write runs.csv, per_class.csv, summary.csv and val_curves.csv of the cross-validation runs."""
    runs = []
    for path in sorted(runs_dir.glob("*/metrics.json")):
        runs.append((path.parent, json.loads(path.read_text())))
    long_rows, class_rows, curves = [], [], []
    for run_dir, r in runs:
        with open(run_dir / "training_log.csv", newline="") as fh:
            log = list(csv.DictReader(fh))
        vm = r["val_metrics"]
        long_rows.append({"run_id": r["run_id"], "backbone": r["arch"], "augmentation": r["aug"],
                          "fold": r["fold"], "seed": r["seed"], "val_macro_f1": r["best_val_macro_f1"],
                          "val_balanced_accuracy": vm["balanced_accuracy"], "val_accuracy": vm["accuracy"],
                          "val_weighted_f1": vm["weighted_f1"], "total_train_s": r["total_train_s"],
                          "best_epoch": r["best_epoch"], "epochs_run": len(log)})
        curves += [{"run_id": r["run_id"], "epoch": int(e["epoch"]), "val_macro_f1": e["val_macro_f1"]} for e in log]
        for cls, m in vm["per_class"].items():
            class_rows.append({"run_id": r["run_id"], "backbone": r["arch"], "augmentation": r["aug"],
                               "fold": r["fold"], "seed": r["seed"], "class": cls,
                               "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    groups = defaultdict(list)
    for row in long_rows:
        groups[(row["backbone"], row["augmentation"])].append(row)
    summary = []
    for (arch, aug), rows in sorted(groups.items()):
        f1 = [r["val_macro_f1"] for r in rows]
        m, sd, lo, hi = _t_ci(f1)
        b_lo, b_hi = _bootstrap_ci(f1)
        summary.append({"backbone": arch, "augmentation": aug, "n_runs": len(rows),
                        "macro_f1_mean": round(m, 4), "macro_f1_std": round(sd, 4),
                        "macro_f1_t_ci95_low": round(lo, 4), "macro_f1_t_ci95_high": round(hi, 4),
                        "macro_f1_boot_ci95_low": round(b_lo, 4), "macro_f1_boot_ci95_high": round(b_hi, 4),
                        "balanced_accuracy_mean": round(st.mean(r["val_balanced_accuracy"] for r in rows), 4),
                        "accuracy_mean": round(st.mean(r["val_accuracy"] for r in rows), 4),
                        "params_m": cfg.models[arch].params_m, "input_size": cfg.models[arch].input_size})
    _write(out_dir / "runs.csv", long_rows)
    _write(out_dir / "per_class.csv", class_rows)
    _write(out_dir / "summary.csv", summary)
    _write(out_dir / "val_curves.csv", curves)


def neutral_tables(split_dir: Path, task: str, out_dir: Path) -> dict:
    """Write splits/<task>_images.csv with neutral image, group and patient ids; return path -> ids."""
    rows = read_csv(split_dir / "split_manifest.csv")
    folds = json.loads((split_dir / "folds.json").read_text())
    cv_paths = [r["path"] for r in read_csv(split_dir / "cv_set.csv")]
    fold_of = {cv_paths[i]: int(k) for k, v in folds.items() for i in v["val"]}
    groups, patients, table, ids = {}, {}, [], {}
    for i, r in enumerate(rows, 1):
        gid = groups.setdefault(r["group"], f"g{len(groups) + 1:04d}")
        pid = patients.setdefault(r["patient"], f"p{len(patients) + 1:04d}")
        ids[r["path"]] = {"image_id": f"i{i:05d}", "group_id": gid}
        table.append({"image_id": f"i{i:05d}", "area": r["area"], "adequacy": r["adequacy"], "group_id": gid,
                      "patient_id": pid, "partition": r["partition"], "fold": fold_of.get(r["path"], -1)})
    _write(out_dir / "splits" / f"{task}_images.csv", table)
    shutil.copy(split_dir / "split_summary.json", out_dir / "splits" / f"{task}_split_summary.json")
    return ids


def export_heldout(test_dir: Path, split_dir: Path, variant: str, out_dir: Path, ids: dict) -> None:
    """Copy held-out metrics, confusion matrices and predictions of every run in `test_dir`."""
    test_rows = read_csv(split_dir / "test.csv")
    (out_dir / "heldout").mkdir(parents=True, exist_ok=True)
    runs, per_class = [], []
    for run in sorted(test_dir.glob("*/metrics.json")):
        m = json.loads(run.read_text())
        d = run.parent
        seed = m["seed"]
        tm = m["test_metrics"]
        runs.append({"variant": variant, "seed": seed, "n_train": m["n_train"], "n_val": m["n_val"],
                     "best_epoch": m["best_epoch"], "val_macro_f1": m["best_val_macro_f1"],
                     "test_macro_f1": tm["macro_f1"], "test_accuracy": tm["accuracy"],
                     "test_balanced_accuracy": tm["balanced_accuracy"], "total_train_s": m["total_train_s"]})
        per_class += [{"variant": variant, "seed": seed, "class": c, **v} for c, v in tm["per_class"].items()]
        shutil.copy(d / "test_confusion_matrix.csv", out_dir / "heldout" / f"confusion_{variant}_seed{seed}.csv")
        preds = read_csv(d / "test_predictions.csv")
        assert [p["path"] for p in preds] == [t["path"] for t in test_rows], "prediction order differs from test.csv"
        _write(out_dir / "heldout" / f"predictions_{variant}_seed{seed}.csv",
               [{"image_id": ids[p["path"]]["image_id"], "group_id": ids[p["path"]]["group_id"],
                 "y_true": p["y_true"], "y_pred": p["y_pred"]} for p in preds])
    _merge(out_dir / "heldout" / "runs.csv", runs, variant)
    _merge(out_dir / "heldout" / "per_class.csv", per_class, variant)


def _merge(path: Path, rows: list[dict], variant: str) -> None:
    """Replace the rows of `variant` in a CSV shared by several variants."""
    kept = [r for r in read_csv(path) if r["variant"] != variant] if path.exists() else []
    _write(path, kept + rows)


_CONFIG_DROP = {"DATASET_ROOT", "PREP_DIR", "PILOT_MANIFEST", "NEAR_DUPS"}
_SPEC_DROP = {"run_dir"}


def clean_run_config(raw: dict) -> dict:
    """Run configuration without paths, timestamps or host details."""
    out = {}
    if "args" in raw:
        out["args"] = {k: v for k, v in raw["args"].items() if k not in _SPEC_DROP}
    if "spec" in raw:
        out["args"] = {k: v for k, v in raw["spec"].items() if k not in _SPEC_DROP}
    out["model"] = raw["model"]
    if "config" in raw:
        out["config"] = {k: v for k, v in raw["config"].items() if k not in _CONFIG_DROP}
    keep_env = ("python", "torch", "timm", "numpy", "cuda", "cudnn", "gpu")
    env = raw.get("env") or {k: v for k, v in raw.items() if k in keep_env}
    out["env"] = {k: v for k, v in env.items() if k in keep_env}
    return out


def export_runs(runs_dir: Path, variant: str, out_dir: Path, ids: dict) -> int:
    """One folder per run under results/runs/<variant>/ with metrics, logs and per-image predictions."""
    count = 0
    for metrics in sorted(runs_dir.glob("*/metrics.json")):
        d = metrics.parent
        dest = out_dir / "runs" / variant / d.name
        dest.mkdir(parents=True, exist_ok=True)
        result = json.loads(metrics.read_text())
        (dest / "metrics.json").write_text(json.dumps(result, indent=2))
        (dest / "run_config.json").write_text(json.dumps(clean_run_config(json.loads((d / "run_config.json").read_text())), indent=2))
        shutil.copy(d / "training_log.csv", dest / "training_log.csv")
        shutil.copy(d / "confusion_matrix.csv", dest / "confusion_matrix.csv")
        files = [("val_predictions.csv", "val_predictions.csv")]
        if (d / "test_predictions.csv").exists():
            files += [("test_predictions.csv", "test_predictions.csv")]
            shutil.copy(d / "test_confusion_matrix.csv", dest / "test_confusion_matrix.csv")
        for src, name in files:
            rows = [{"image_id": ids[r["path"]]["image_id"], "group_id": ids[r["path"]]["group_id"],
                     "y_true": r["y_true"], "y_pred": r["y_pred"]} for r in read_csv(d / src)]
            _write(dest / name, rows)
        count += 1
    return count
