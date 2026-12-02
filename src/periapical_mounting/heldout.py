"""Held-out evaluation: macro-F1 per seed, group-bootstrap intervals, error structure, split audit."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from periapical_mounting import paths
from periapical_mounting.constants import MOUNT_ORDER
from periapical_mounting.heldout_data import images, predictions

UPPER, LOWER = MOUNT_ORDER[:7], MOUNT_ORDER[7:]
SIDE = {r: (i < 3) - (i > 3) for arch in (UPPER, LOWER) for i, r in enumerate(arch)}


def group_bootstrap(pred: pd.DataFrame, draws: int = 2000, seed: int = 0):
    """Macro-F1 and its percentile interval, resampling held-out groups."""
    groups = pred.group_id.unique()
    by_group = {g: pred[pred.group_id == g] for g in groups}
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(draws):
        sample = pd.concat([by_group[g] for g in rng.choice(groups, len(groups), replace=True)])
        scores.append(f1_score(sample.y_true, sample.y_pred, average="macro"))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return f1_score(pred.y_true, pred.y_pred, average="macro"), lo, hi, len(groups)


def macro_f1_table(results=None) -> list[dict]:
    """One row per held-out run with its macro-F1."""
    base = results or paths.results_dir()
    runs = pd.read_csv(base / "heldout" / "runs.csv")
    return runs.to_dict("records")


def bootstrap_lines(results=None) -> list[str]:
    lines = []
    for variant, label, seeds in (("region", "region", (0, 1, 2)), ("region_val_grouped", "region (grouped validation)", (0,)),
                                  ("quality", "quality", (0,))):
        for s in seeds:
            pred = predictions(variant, s, results)
            f1, lo, hi, n_groups = group_bootstrap(pred)
            lines.append(f"{label} seed{s}: n {len(pred)} groups {n_groups} macro-F1 {f1:.4f} group-bootstrap 95% "
                         f"[{lo:.3f}, {hi:.3f}] (half-width {(hi - lo) / 2:.3f})")
    return lines


def seed_summary(results=None) -> str:
    runs = pd.DataFrame(macro_f1_table(results))
    base = runs[runs.variant == "region"].sort_values("seed")
    f1 = base.test_macro_f1.to_numpy()
    return (f"region macro-F1 by seed {', '.join(f'{v:.4f}' for v in f1)}; mean {f1.mean():.4f}, "
            f"sd {f1.std(ddof=1):.4f} over {len(f1)} seeds")


def split_audit(results=None) -> list[str]:
    """Held-out construction of the pseudo-series, error structure and accuracy by image quality."""
    meta = images("region", results)
    held = meta[meta.partition == "test"]
    groups = held.groupby("group_id")
    n_regions = groups.area.nunique()
    eligible = n_regions[n_regions >= 2]
    multi_patient = int(sum(held[held.group_id.isin(eligible.index)].groupby("group_id").patient_id.nunique() > 1))
    lines = [f"Held-out construction: all groups={len(n_regions)}; eligible groups={len(eligible)}; "
             f"excluded singleton-region groups={len(n_regions) - len(eligible)}; images per draw={int(eligible.sum())}; "
             f"median regions={np.median(eligible):g}; range={eligible.min()}-{eligible.max()}; "
             f"eligible groups spanning multiple patient ids={multi_patient}."]
    pred = predictions("region", 0, results).merge(held[["image_id", "adequacy"]], on="image_id")
    wrong = pred[pred.y_true != pred.y_pred]
    cross = pred[pred.y_true.isin(UPPER) != pred.y_pred.isin(UPPER)]
    opposite = pred[pred.y_true.map(SIDE) * pred.y_pred.map(SIDE) == -1]
    lines.append(f"Served held-out errors: total={len(wrong)}, opposite-side={len(opposite)}, cross-arch={len(cross)}, "
                 f"cross-arch inadequate={int((cross.adequacy == 'inadequate').sum())}.")
    for quality in ("adequate", "inadequate"):
        sub = pred[pred.adequacy == quality]
        right = int((sub.y_true == sub.y_pred).sum())
        lines.append(f"Held-out {quality}: correct={right}/{len(sub)}, accuracy={100 * right / len(sub):.1f}%, "
                     f"errors={len(sub) - right}.")
    return lines


def run(results=None) -> str:
    return "\n".join([seed_summary(results)] + bootstrap_lines(results) + [""] + split_audit(results))
