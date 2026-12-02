"""Blind pilot: readers placed periapical radiographs on the chart without seeing the model output.

The reference is the slot a reader chose first. Every analysis here reads the released per-image
rows (results/pilot) and the cached model probabilities; it never touches a radiograph.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from periapical_mounting import paths
from periapical_mounting.constants import MOUNT_ORDER, SLOTS
from periapical_mounting.mounting import assign_all
from periapical_mounting.stats import cluster_bootstrap, kappa, percentile_interval, wilson


@dataclass
class Pilot:
    rows: list[dict]
    probs: np.ndarray

    @property
    def reader(self):
        return [r["reader_id"] for r in self.rows]

    @property
    def series(self):
        return [r["series_id"] for r in self.rows]

    def column(self, name):
        return [r[name] for r in self.rows]

    @property
    def top1(self) -> np.ndarray:
        return self.probs.argmax(1)

    @property
    def first(self) -> np.ndarray:
        return np.array([SLOTS.index(s) for s in self.column("first_placed_slot")])

    @property
    def final(self) -> np.ndarray:
        return np.array([SLOTS.index(s) for s in self.column("final_slot")])

    def joint(self) -> np.ndarray:
        return assign_all(self.probs, self.series)


def load_pilot(variant: str = "seed0", results: Path | None = None) -> Pilot:
    """Per-image rows plus the probabilities of the chosen model variant (seed0 or val_grouped)."""
    base = (results or paths.results_dir()) / "pilot"
    with open(base / "pilot_rows.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["image_id"], r["reader_id"], r["series_id"] = int(r["image_id"]), int(r["reader_id"]), int(r["series_id"])
        r["predicted_score"] = float(r["predicted_score"])
    name = "probabilities_seed0.csv" if variant == "seed0" else f"probabilities_{variant}.csv"
    frame = pd.read_csv(base / name, dtype={c: np.float32 for c in SLOTS})
    assert frame["image_id"].tolist() == [r["image_id"] for r in rows], "probability rows differ from pilot rows"
    return Pilot(rows, frame[SLOTS].to_numpy(dtype=np.float32))


# ---------------------------------------------------------------- agreement, kappa, intervals

def agreement(pred, ref, ix=None) -> float:
    pred, ref = np.asarray(pred), np.asarray(ref)
    if ix is not None:
        pred, ref = pred[ix], ref[ix]
    return float((pred == ref).mean())


def agreement_table(p: Pilot, draws: int = 2000) -> list[dict]:
    """Agreement and kappa of the per-image and joint predictions, with reader-cluster intervals."""
    joint = p.joint()
    out = []
    for col, ref in (("first_placed_slot", p.first), ("final_slot", p.final)):
        for name, pred in (("per-image", p.top1), ("joint", joint)):
            boot = cluster_bootstrap(
                p.reader, lambda ix: (agreement(pred, ref, ix),
                                      kappa([SLOTS[k] for k in ref[ix]], [SLOTS[k] for k in pred[ix]])),
                draws=draws)
            a_lo, a_hi = percentile_interval(boot[:, 0])
            k_lo, k_hi = percentile_interval(boot[:, 1])
            out.append({"reference": col, "mode": name, "agreement": agreement(pred, ref),
                        "agree_lo": a_lo, "agree_hi": a_hi,
                        "kappa": kappa([SLOTS[k] for k in ref], [SLOTS[k] for k in pred]),
                        "kappa_lo": k_lo, "kappa_hi": k_hi})
    return out


def slot_table(p: Pilot) -> list[dict]:
    """Agreement with the first placement per slot, before and after joint assignment."""
    joint, top, ref = p.joint(), p.top1, p.first
    rows = []
    for slot in MOUNT_ORDER:
        j = SLOTS.index(slot)
        ix = np.flatnonzero(ref == j)
        rows.append({"slot": slot, "n": len(ix), "agree_indep": int((top[ix] == j).sum()),
                     "agree_joint": int((joint[ix] == j).sum())})
    return rows


def slot_intervals(p: Pilot, draws: int = 2000) -> list[dict]:
    """Reader-cluster bootstrap interval of the per-slot agreement (descriptive)."""
    top, joint, ref = p.top1, p.joint(), p.first
    readers = sorted(set(p.reader))
    counts = np.zeros((len(readers), 14), dtype=int)
    hits = np.zeros((2, len(readers), 14), dtype=int)
    for k, r in enumerate(p.reader):
        i, j = readers.index(r), ref[k]
        counts[i, j] += 1
        hits[:, i, j] += [top[k] == j, joint[k] == j]
    rng = np.random.default_rng(0)
    pick = rng.integers(len(readers), size=(draws, len(readers)))
    denom = counts[pick].sum(1)
    out = []
    for slot in MOUNT_ORDER:
        j = SLOTS.index(slot)
        row = {"slot": slot, "n": int(counts[:, j].sum())}
        for mode, name in enumerate(("per_image", "joint")):
            keep = denom[:, j] > 0
            est = hits[mode][pick].sum(1)[keep, j] / denom[keep, j]
            lo, hi = np.percentile(est, [2.5, 97.5])
            row.update({name: hits[mode, :, j].sum() / counts[:, j].sum(), f"{name}_lo": lo, f"{name}_hi": hi})
        out.append(row)
    return out


# ---------------------------------------------------------------- descriptive report

UPPER = set(MOUNT_ORDER[:7])
POS = {r: MOUNT_ORDER.index(r) % 7 for r in MOUNT_ORDER}
SIDE = {r: ("R" if POS[r] < 3 else "M" if POS[r] == 3 else "L") for r in MOUNT_ORDER}
PREMOLAR_MOLAR = {("PMSD", "MSD"), ("PMSE", "MSE"), ("PMID", "MID"), ("PMIE", "MIE")}
SCORE_BINS = [(0.0, 0.7, "<0.70"), (0.7, 0.9, "0.70-0.90"), (0.9, 0.95, "0.90-0.95"), (0.95, 1.01, ">=0.95")]
LABEL_SMOOTHING, N_CLASSES = 0.1, 14


def confusion_kind(true: str, pred: str) -> str:
    if (true, pred) in PREMOLAR_MOLAR or (pred, true) in PREMOLAR_MOLAR:
        return "premolar<->molar, same arch and side"
    if (true in UPPER) != (pred in UPPER):
        return "cross-arch"
    if abs(POS[true] - POS[pred]) == 1:
        return "adjacent slot, same arch (other)"
    if SIDE[true] != SIDE[pred] and abs(POS[true] - 3) == abs(POS[pred] - 3):
        return "mirror slot, other side"
    return "same arch, non-adjacent"


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Probability that a score from `pos` exceeds one from `neg`, ties counting one half."""
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def _pct(k: int, n: int) -> str:
    _, lo, hi = wilson(k, n)
    return f"{k}/{n} = {100 * k / n:.1f}% (Wilson 95% CI {100 * lo:.1f} to {100 * hi:.1f})"


def heldout_per_slot(results: Path) -> pd.DataFrame:
    """Held-out F1 (seeds 0 to 2), recall of seed 0 and support per slot."""
    table = pd.read_csv(results / "heldout" / "per_class.csv")
    table = table[table.variant == "region"]
    out = pd.DataFrame(index=SLOTS)
    for s in (0, 1, 2):
        sub = table[table.seed == s].set_index("class")
        out[f"f1_s{s}"] = sub["f1"]
        if s == 0:
            out["recall_s0"] = sub["recall"]
    cm = pd.read_csv(results / "heldout" / "confusion_region_seed0.csv", index_col=0)
    out["n"] = cm.sum(axis=1)
    return out


def pilot_report(p: Pilot, results: Path | None = None, out_dir: Path | None = None) -> str:
    """Descriptive analyses of the first placements: score bins, per-slot agreement, confusions."""
    results = results or paths.results_dir()
    df = pd.DataFrame(p.rows)
    df["predicted_slot"] = [SLOTS[k] for k in p.top1]
    df["agree_first"] = df.first_placed_slot == df.predicted_slot
    df["agree_final"] = df.final_slot == df.predicted_slot
    n = len(df)
    lines: list[str] = []
    say = lines.append
    say(f"rows: {n}; readers: {df.reader_id.nunique()}; series: {df.series_id.nunique()}")
    say("Wilson intervals treat images as independent; images are clustered in readers, so they are too narrow.")
    say("")

    say("0. AGREEMENT AND KAPPA")
    say(f"  agreement, first placement: {_pct(int(df.agree_first.sum()), n)}")
    say(f"  agreement, final slot:      {_pct(int(df.agree_final.sum()), n)}")
    for col in ("first_placed_slot", "final_slot"):
        boot = cluster_bootstrap(df.reader_id.tolist(), lambda ix, c=col: kappa(
            df[c].iloc[ix], df.predicted_slot.iloc[ix]), draws=2000)
        lo, hi = percentile_interval(boot)
        say(f"  Cohen's kappa {col}: {kappa(df[col], df.predicted_slot):.3f} (cluster bootstrap 95% CI {lo:.3f} to {hi:.3f})")
    say("")

    say("1. AGREEMENT (FIRST PLACEMENT) BY MODEL SCORE BIN")
    s = df.predicted_score
    say(f"  score quantiles: min {s.min():.3f}, p10 {s.quantile(.1):.3f}, p25 {s.quantile(.25):.3f},"
        f" median {s.median():.3f}, p75 {s.quantile(.75):.3f}, p90 {s.quantile(.9):.3f}, max {s.max():.3f}")
    bins = []
    for lo, hi, label in SCORE_BINS:
        m = (s >= lo) & (s < hi)
        k, nn = int(df.agree_first[m].sum()), int(m.sum())
        _, wl, wh = wilson(k, nn)
        bins.append({"bin": label, "n": nn, "agree": k, "rate": k / nn if nn else float("nan"),
                     "wilson_lo": wl, "wilson_hi": wh, "agree_final": int(df.agree_final[m].sum())})
        say(f"  {label:>10}: {_pct(k, nn) if nn else 'n = 0'}")
    say("  quartile bins (equal counts):")
    for interval, g in df.groupby(pd.qcut(s, 4), observed=True):
        say(f"    {str(interval):>20}: {_pct(int(g.agree_first.sum()), len(g))}")
    say("")

    target = 1 - LABEL_SMOOTHING + LABEL_SMOOTHING / N_CLASSES
    say("2. SCORE COMPRESSION UNDER LABEL SMOOTHING")
    say(f"  label smoothing {LABEL_SMOOTHING} over {N_CLASSES} classes gives the true class a training"
        f" target of {target:.4f} (other classes {LABEL_SMOOTHING / N_CLASSES:.4f}).")
    for t in (0.85, 0.90, target, 0.93, 0.95):
        say(f"  share of scores >= {t:.4f}: {100 * (s >= t).mean():.1f}% ({int((s >= t).sum())} images)")
    say(f"  scores within +-0.05 of the target ({target - .05:.3f} to {target + .05:.3f}):"
        f" {100 * ((s - target).abs() <= .05).mean():.1f}%")
    say(f"  scores below 0.70: {int((s < .7).sum())} images")
    say("")

    say("3. SCORE OF AGREEING VS DISAGREEING IMAGES (first placement)")
    a, d = s[df.agree_first].to_numpy(), s[~df.agree_first].to_numpy()
    say(f"  agreeing    n={len(a):3d}: median {np.median(a):.3f}, IQR {np.quantile(a, .25):.3f} to {np.quantile(a, .75):.3f}")
    say(f"  disagreeing n={len(d):3d}: median {np.median(d):.3f}, IQR {np.quantile(d, .25):.3f} to {np.quantile(d, .75):.3f}")
    say(f"  AUROC of the score for agreement: {auroc(a, d):.3f}")
    say(f"  disagreeing images with score >= 0.90: {int((d >= .9).sum())} of {len(d)}")
    say("")

    say("4. AGREEMENT PER FIRST-PLACED SLOT, NEXT TO HELD-OUT F1 (chart order)")
    held = heldout_per_slot(results)
    say(f"  {'slot':6} {'n':>3} {'agree':>5} {'rate':>6} {'Wilson 95% CI':>16} {'pilotF1':>7}"
        f" {'HO-F1 s0':>8} {'HO-F1 mean3':>11} {'HO-rec s0':>9} {'HO n':>4}")
    region_rows = []
    for r in MOUNT_ORDER:
        m = df.first_placed_slot == r
        k, nn = int(df.agree_first[m].sum()), int(m.sum())
        n_pred = int((df.predicted_slot == r).sum())
        k_pred = int(((df.predicted_slot == r) & df.agree_first).sum())
        rec, prec = k / nn, k_pred / n_pred if n_pred else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if n_pred and prec + rec > 0 else float("nan")
        _, wl, wh = wilson(k, nn)
        h = held.loc[r]
        f1s = [h.f1_s0, h.f1_s1, h.f1_s2]
        region_rows.append({"slot": r, "pilot_n_first": nn, "pilot_agree": k, "pilot_rate": rec,
                            "wilson_lo": wl, "wilson_hi": wh, "pilot_n_predicted": n_pred,
                            "pilot_precision": prec, "pilot_f1": f1, "heldout_f1_seed0": h.f1_s0,
                            "heldout_f1_mean3": np.mean(f1s), "heldout_f1_sd3": np.std(f1s, ddof=1),
                            "heldout_recall_seed0": h.recall_s0, "heldout_n": int(h.n)})
        say(f"  {r:6} {nn:3d} {k:5d} {100 * rec:5.1f}% {100 * wl:6.1f} to {100 * wh:5.1f}% {f1:7.3f}"
            f" {h.f1_s0:8.3f} {np.mean(f1s):7.3f}+-{np.std(f1s, ddof=1):.3f} {h.recall_s0:9.3f} {int(h.n):4d}")
    reg = pd.DataFrame(region_rows)
    rho = lambda a, b: reg[[a, b]].corr(method="spearman").iloc[0, 1]  # noqa: E731
    say(f"  Spearman over 14 slots: pilot agreement vs held-out F1 seed 0 {rho('pilot_rate', 'heldout_f1_seed0'):.2f};"
        f" vs 3-seed mean F1 {rho('pilot_rate', 'heldout_f1_mean3'):.2f};"
        f" pilot F1 vs held-out F1 seed 0 {rho('pilot_f1', 'heldout_f1_seed0'):.2f};"
        f" pilot agreement vs held-out recall seed 0 {rho('pilot_rate', 'heldout_recall_seed0'):.2f}")
    groups = {"premolar slots (PMSD, PMSE, PMID, PMIE)": ["PMSD", "PMSE", "PMID", "PMIE"],
              "molar slots (MSD, MSE, MID, MIE)": ["MSD", "MSE", "MID", "MIE"],
              "anterior slots (ILCSD, ICS, ILCSE, CID, II, CIE)": ["ILCSD", "ICS", "ILCSE", "CID", "II", "CIE"]}
    for label, slots in groups.items():
        m = df.first_placed_slot.isin(slots)
        say(f"  {label}: {_pct(int(df.agree_first[m].sum()), int(m.sum()))}")
    say("")

    say("5. DISAGREEMENTS (first placement != prediction)")
    dis = df[~df.agree_first]
    pairs = dis.groupby(["first_placed_slot", "predicted_slot"]).size().sort_values(ascending=False)
    say(f"  {len(dis)} disagreements; most frequent (placed -> predicted):")
    for (t, q), c in pairs.items():
        if c < 2:
            break
        say(f"    {t:>5} -> {q:<5} {c:2d}  [{confusion_kind(t, q)}]")
    say(f"  pairs seen once: {int((pairs == 1).sum())}")
    kinds = dis.apply(lambda r: confusion_kind(r.first_placed_slot, r.predicted_slot), axis=1).value_counts()
    for name, c in kinds.items():
        say(f"    {name}: {c} ({100 * c / len(dis):.0f}%)")
    say("")

    say("6. PER READER (first placement)")
    for rid, g in df.groupby("reader_id"):
        say(f"  reader {rid:>3}: series {g.series_id.nunique()}, images {len(g):3d},"
            f" agreement {_pct(int(g.agree_first.sum()), len(g))},"
            f" kappa {kappa(g.first_placed_slot, g.predicted_slot):.3f},"
            f" slot changes {int((g.first_placed_slot != g.final_slot).sum())}")
    per = df.groupby("reader_id").agree_first.mean()
    sizes = df.groupby("reader_id").size()
    say(f"  reader agreement: median {100 * per.median():.1f}%, range {100 * per.min():.1f}% to {100 * per.max():.1f}%;"
        f" images per reader {sizes.min()} to {sizes.max()}")
    say("")

    say("7. SELF-CORRECTIONS (first placement != final slot)")
    ch = df[df.first_placed_slot != df.final_slot]
    to_pred = ch.final_slot == ch.predicted_slot
    from_pred = ch.first_placed_slot == ch.predicted_slot
    say(f"  images whose slot changed after the first placement: {len(ch)} of {n} ({100 * len(ch) / n:.1f}%)")
    say(f"    moved onto the model's slot: {int(to_pred.sum())}; away from it: {int(from_pred.sum())};"
        f" between two other slots: {int((~to_pred & ~from_pred).sum())}")
    say(f"    net change in agreeing images: {int(to_pred.sum()) - int(from_pred.sum()):+d}"
        f" (first {int(df.agree_first.sum())} -> final {int(df.agree_final.sum())})")
    say("")

    say("8. SERIES SIZE (analysed images per series)")
    size = df.groupby("series_id").size()
    say(f"  {len(size)} series: {int((size == 14).sum())} complete with 14 images, {int((size < 14).sum())} partial"
        f" with {int(size[size < 14].min())} to {int(size[size < 14].max())} images; series per reader"
        f" {df.groupby('reader_id').series_id.nunique().min()} to {df.groupby('reader_id').series_id.nunique().max()}")
    full, part = df[df.series_id.isin(size[size == 14].index)], df[df.series_id.isin(size[size < 14].index)]
    say(f"  agreement in complete series {_pct(int(full.agree_first.sum()), len(full))};"
        f" in partial series {_pct(int(part.agree_first.sum()), len(part))}")

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        reg.to_csv(out_dir / "pilot_per_slot.csv", index=False, float_format="%.4f")
        pd.DataFrame(bins).to_csv(out_dir / "pilot_score_bins.csv", index=False, float_format="%.4f")
    return "\n".join(lines)


def collision_count(p: Pilot) -> dict:
    """Images whose per-image slot is also the per-image slot of another image of the same series."""
    top = p.top1
    flagged = np.zeros(len(top), dtype=bool)
    for ix in _series_ix(p).values():
        values, counts = np.unique(top[ix], return_counts=True)
        repeated = set(values[counts > 1])
        flagged[ix] = [t in repeated for t in top[ix]]
    return {"flagged": int(flagged.sum()), "mask": flagged}


def _series_ix(p: Pilot) -> dict:
    from periapical_mounting.mounting import series_members
    return series_members(p.series)
