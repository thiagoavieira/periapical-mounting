"""Figures of the paper: held-out confusion matrix and per-slot pilot agreement.

Both are drawn at a single-column width (3.33 in) with embedded TrueType text.
"""
import matplotlib as mpl
import numpy as np
import pandas as pd

from periapical_mounting import paths
from periapical_mounting.constants import MOUNT_ORDER
from periapical_mounting.pilot import load_pilot, slot_table
from periapical_mounting.stats import wilson

BLUE, VERMILION, GREY = "#0072B2", "#D55E00", "#666666"


def _style():
    mpl.use("Agg")
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.2,
        "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    })


def confusion_matrix(seed: int = 0) -> np.ndarray:
    """Held-out confusion matrix reordered to the chart order (rows = reference)."""
    frame = pd.read_csv(paths.results_dir() / "heldout" / f"confusion_region_seed{seed}.csv", index_col=0)
    return frame.loc[MOUNT_ORDER, MOUNT_ORDER].to_numpy()


def draw_confusion(out_dir) -> str:
    import matplotlib.pyplot as plt

    mat = confusion_matrix()
    norm = mat / mat.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.33, 3.05), constrained_layout=True)
    im = ax.imshow(norm, cmap="cividis", vmin=0, vmax=1)
    for i in range(14):
        for j in range(14):
            if mat[i, j]:
                ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=7,
                        color="black" if norm[i, j] > 0.55 else "white")
    ax.set_xticks(range(14), MOUNT_ORDER, rotation=90)
    ax.set_yticks(range(14), MOUNT_ORDER)
    ax.tick_params(length=0, pad=1.5)
    ax.set_xlabel("Predicted slot", labelpad=2)
    ax.set_ylabel("Reference slot", labelpad=2)
    ax.axhline(6.5, color="white", lw=0.9)
    ax.axvline(6.5, color="white", lw=0.9)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Row-normalized rate", labelpad=2)
    cb.ax.tick_params(labelsize=6, length=2)
    cb.outline.set_linewidth(0.5)
    fig.savefig(out_dir / "fig_confusion.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    big = sorted(((MOUNT_ORDER[i], MOUNT_ORDER[j], int(mat[i, j])) for i in range(14) for j in range(14)
                  if i != j and mat[i, j] >= 5), key=lambda t: -t[2])
    return f"confusion: n={mat.sum()} correct={np.trace(mat)} off-diagonal cells >= 5: {big}"


def draw_pilot_slots(out_dir) -> list[str]:
    import matplotlib.pyplot as plt

    table = slot_table(load_pilot())
    fig, ax = plt.subplots(figsize=(3.33, 2.45), constrained_layout=True)
    ax.axvspan(-0.5, 6.5, color="0.93", lw=0, zorder=0)
    ax.text(3.0, 0.205, "maxilla", ha="center", va="bottom", fontsize=7, style="italic", color=GREY)
    ax.text(10.0, 0.205, "mandible", ha="center", va="bottom", fontsize=7, style="italic", color=GREY)
    lines = []
    for i, row in enumerate(table):
        for offset, key, filled, color, label in [(-0.15, "agree_indep", False, BLUE, "Per-image"),
                                                  (0.15, "agree_joint", True, VERMILION, "Joint assignment")]:
            p, lo, hi = wilson(row[key], row["n"])
            ax.errorbar(i + offset, p, yerr=[[p - lo], [hi - p]], fmt="o", ms=3.2, color=color,
                        mfc=color if filled else "white", elinewidth=0.65, capsize=1.5, capthick=0.65,
                        label=label if i == 0 else None, zorder=3)
            lines.append(f"pilot figure {row['slot']} {key}: n={row['n']}, p={p:.6f}, Wilson95=[{lo:.6f},{hi:.6f}]")
    ax.set_xlim(-0.5, 13.5)
    ax.set_ylim(0.19, 1.03)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(range(14), [f"{r['slot']} ({r['n']})" for r in table], rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel("Agreement")
    ax.grid(axis="y", color="0.85", lw=0.4, zorder=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="lower center", frameon=False, handletextpad=0.2, borderpad=0.2, ncol=2,
              columnspacing=0.8, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out_dir / "fig_pilot_slots.pdf", bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    return lines


def score_bins() -> list[str]:
    p = load_pilot()
    score = np.array([r["predicted_score"] for r in p.rows])
    hit = p.first == p.top1
    lines = []
    for lo_b, hi_b in [(0.0, 0.70), (0.70, 0.90), (0.90, 0.95), (0.95, 1.01)]:
        m = (score >= lo_b) & (score < hi_b)
        pr, lo, hi = wilson(int(hit[m].sum()), int(m.sum()))
        lines.append(f"score [{lo_b:.2f},{hi_b:.2f}): {int(hit[m].sum())}/{int(m.sum())} = {pr:.3f} "
                     f"(Wilson {lo:.3f} to {hi:.3f})")
    return lines


def draw_cv_folds(out_dir) -> str:
    """Per-fold validation macro-F1 of every configuration (analysis plot)."""
    import matplotlib.pyplot as plt

    runs = pd.read_csv(paths.results_dir() / "cv" / "runs.csv")
    runs["config"] = runs.backbone + " " + runs.augmentation
    order = runs.groupby("config").val_macro_f1.mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(3.33, 2.3), constrained_layout=True)
    for i, c in enumerate(order):
        v = runs[runs.config == c].val_macro_f1
        ax.plot(v, [i] * len(v), "o", ms=3, color=BLUE, alpha=0.7)
        ax.plot([v.mean()], [i], "|", ms=10, color=VERMILION)
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Validation macro-F1 per fold")
    ax.grid(axis="x", color="0.85", lw=0.4)
    fig.savefig(out_dir / "plot_cv_folds.pdf", bbox_inches="tight")
    plt.close(fig)
    return f"cv folds plot: {len(runs)} runs"


def draw_learning_curves(out_dir) -> str:
    """Validation macro-F1 against epoch for the headline configuration, one line per fold."""
    import matplotlib.pyplot as plt

    curves = pd.read_csv(paths.results_dir() / "cv" / "val_curves.csv")
    ids = sorted(r for r in curves.run_id.unique() if r.startswith("convnext_tiny__aug__fold"))
    fig, ax = plt.subplots(figsize=(3.33, 2.3), constrained_layout=True)
    for rid in ids:
        c = curves[curves.run_id == rid]
        ax.plot(c.epoch, c.val_macro_f1, lw=0.8, label=rid.split("__")[2])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.legend(frameon=False, ncol=2, fontsize=6)
    fig.savefig(out_dir / "plot_learning_curves.pdf", bbox_inches="tight")
    plt.close(fig)
    return f"learning curves: {len(ids)} folds"


def draw_heldout_per_slot(out_dir) -> str:
    """Held-out F1 per slot for the three seeds (analysis plot)."""
    import matplotlib.pyplot as plt

    table = pd.read_csv(paths.results_dir() / "heldout" / "per_class.csv")
    table = table[table.variant == "region"]
    fig, ax = plt.subplots(figsize=(3.33, 2.3), constrained_layout=True)
    for s, g in table.groupby("seed"):
        g = g.set_index("class").loc[MOUNT_ORDER]
        ax.plot(range(14), g.f1, "o-", ms=3, lw=0.6, label=f"seed {s}")
    ax.set_xticks(range(14), MOUNT_ORDER, rotation=90)
    ax.set_ylabel("Held-out F1")
    ax.legend(frameon=False, fontsize=6)
    fig.savefig(out_dir / "plot_heldout_per_slot.pdf", bbox_inches="tight")
    plt.close(fig)
    return "held-out per-slot plot"


def run() -> str:
    _style()
    out = paths.figures_dir()
    out.mkdir(parents=True, exist_ok=True)
    return "\n".join([draw_confusion(out)] + draw_pilot_slots(out) + score_bins()
                     + [draw_cv_folds(out), draw_learning_curves(out), draw_heldout_per_slot(out)])
