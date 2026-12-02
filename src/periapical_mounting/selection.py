"""Backbone selection statistics on the five-fold cross-validation (results/cv)."""
import math

import numpy as np
import pandas as pd
from scipy import stats

from periapical_mounting import paths

CONFIGS = ["convnext_tiny__aug", "convnext_tiny__noaug", "coatnet_1__noaug", "coatnet_1__aug",
           "effnetv2_s__noaug", "effnet_b0__noaug"]
Q05_NEMENYI_6 = 2.850  # studentized range quantile for six configurations, alpha 0.05
COMPARISONS = [("convnext_tiny__aug", "coatnet_1__aug"), ("convnext_tiny__aug", "coatnet_1__noaug"),
               ("convnext_tiny__noaug", "coatnet_1__noaug"), ("convnext_tiny__noaug", "coatnet_1__aug")]
ROPE = 0.01


def load(results=None):
    base = (results or paths.results_dir()) / "cv"
    runs = pd.read_csv(base / "runs.csv")
    runs["config"] = runs.backbone + "__" + runs.augmentation
    curves = pd.read_csv(base / "val_curves.csv")
    return runs, curves


def per_fold(runs, column):
    return {c: runs[runs.config == c].sort_values("fold")[column].to_numpy() for c in CONFIGS}


def friedman_nemenyi(f1: dict) -> dict:
    m = np.array([f1[c] for c in CONFIGS]).T
    n, k = m.shape
    chi2, p = stats.friedmanchisquare(*[m[:, j] for j in range(k)])
    ranks = np.array([stats.rankdata(-row) for row in m]).mean(0)
    return {"chi2": chi2, "p": p, "iman_davenport": (n - 1) * chi2 / (n * (k - 1) - chi2),
            "avg_ranks": dict(zip(CONFIGS, ranks)), "cd": Q05_NEMENYI_6 * math.sqrt(k * (k + 1) / (6 * n))}


def paired_comparison(a, b, seed: int = 0) -> dict:
    """Paired differences over folds with a naive bootstrap, a plain t and a correlated-t posterior."""
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    rng = np.random.default_rng(seed)
    boot = rng.choice(d, size=(10000, n), replace=True).mean(1)
    t_lo, t_hi = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / math.sqrt(n))
    rho = 1 / n  # test share of each fold, Nadeau-Bengio correction
    post = stats.t(df=n - 1, loc=d.mean(), scale=d.std(ddof=1) * math.sqrt(1 / n + rho / (1 - rho)))
    return {"diffs": d, "mean": d.mean(), "sd": d.std(ddof=1), "wins": int((d > 0).sum()),
            "wilcoxon": stats.wilcoxon(d) if np.any(d != 0) else None,
            "boot_ci": tuple(np.percentile(boot, [2.5, 97.5])),
            "rope": (np.mean(np.abs(boot) <= ROPE), np.mean(boot > ROPE), np.mean(boot < -ROPE)),
            "t_ci": (t_lo, t_hi), "post_ci": post.interval(0.95),
            "p_left": post.cdf(-ROPE), "p_rope": post.cdf(ROPE) - post.cdf(-ROPE), "p_right": 1 - post.cdf(ROPE)}


def peak_optimism(curves: pd.DataFrame, run_id: str) -> tuple[float, float]:
    """Best-epoch validation F1 minus the mean of the surrounding five epochs and of the last five."""
    vals = curves[curves.run_id == run_id].sort_values("epoch").val_macro_f1.to_numpy()
    best = int(np.argmax(vals))
    return vals[best] - vals[max(0, best - 2): best + 3].mean(), vals[best] - vals[-5:].mean()


def report(results=None) -> str:
    runs, curves = load(results)
    f1 = per_fold(runs, "val_macro_f1")
    epochs = per_fold(runs, "best_epoch")
    lines = ["per-fold macro-F1 (one value per fold):"]
    for c in CONFIGS:
        lines.append(f"  {c:22s} " + " ".join(f"{v:.4f}" for v in f1[c]) + f"  mean {f1[c].mean():.4f} "
                     f"sd {f1[c].std(ddof=1):.4f}  best epochs {epochs[c].tolist()}")
    fn = friedman_nemenyi(f1)
    lines += ["", f"Friedman chi2={fn['chi2']:.2f} p={fn['p']:.4f}; Iman-Davenport F={fn['iman_davenport']:.2f}",
              "avg ranks: " + ", ".join(f"{c} {r:.2f}" for c, r in fn["avg_ranks"].items()) + f"; CD {fn['cd']:.2f}",
              f"max possible rank gap 5.0; CD/max = {fn['cd'] / 5:.2f}"]
    for a, b in COMPARISONS:
        r = paired_comparison(f1[a], f1[b])
        w = r["wilcoxon"]
        lines += ["", f"{a} - {b}: diffs {np.round(r['diffs'], 4)} mean {r['mean']:+.4f} sd {r['sd']:.4f} wins {r['wins']}/5"
                  + (f" Wilcoxon W={w.statistic:.0f} p={w.pvalue:.4f}" if w else ""),
                  f"   naive bootstrap 95% [{r['boot_ci'][0]:+.4f}, {r['boot_ci'][1]:+.4f}]  in ROPE {r['rope'][0] * 100:.1f}%"
                  f"  above {r['rope'][1] * 100:.1f}%  below {r['rope'][2] * 100:.1f}%",
                  f"   plain t 95% [{r['t_ci'][0]:+.4f}, {r['t_ci'][1]:+.4f}]",
                  f"   correlated t (rho=0.2): 95% [{r['post_ci'][0]:+.4f}, {r['post_ci'][1]:+.4f}]"
                  f"  P(left)={r['p_left']:.3f} P(rope)={r['p_rope']:.3f} P(right)={r['p_right']:.3f}"]
    lines += ["", f"distinct bootstrap multisets of 5 values: {math.comb(5 + 5 - 1, 5)}", "",
              "Peak-picking optimism (val F1 at best epoch minus mean val F1 of epochs best-2..best+2):"]
    for c in CONFIGS:
        sub = runs[runs.config == c].sort_values("fold")
        gaps = np.array([peak_optimism(curves, rid) for rid in sub.run_id])
        lines.append(f"  {c:22s} best-vs-window gap mean {gaps[:, 0].mean():+.4f}   best-vs-last5 gap mean "
                     f"{gaps[:, 1].mean():+.4f}  n_epochs_run mean {sub.epochs_run.mean():.1f}")
    lines += ["", "Training time per epoch (s), from total_train_s / epochs run:"]
    for c in CONFIGS:
        sub = runs[runs.config == c]
        lines.append(f"  {c:22s} per epoch {(sub.total_train_s / sub.epochs_run).mean():6.1f}  "
                     f"per fold {sub.total_train_s.mean():6.0f}")
    base = (results or paths.results_dir()) / "heldout" / "runs.csv"
    held = pd.read_csv(base)
    lines += ["", "Held-out runs:"]
    for _, r in held[held.variant == "region"].sort_values("seed").iterrows():
        lines.append(f"  seed {r.seed}: n_train {r.n_train} n_val {r.n_val} best_epoch {r.best_epoch} "
                     f"internal-val F1 {r.val_macro_f1:.4f} test F1 {r.test_macro_f1:.4f}")
    return "\n".join(lines)
