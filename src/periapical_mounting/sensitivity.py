"""Sensitivity analyses of the pilot result: repeated radiographs, series completeness, collisions.

Two readers' uploads can contain the same radiograph twice. The pixel_id column of the pilot rows
is a neutral identifier of the decoded pixels, so repeated radiographs are found without the images.
"""
import numpy as np

from periapical_mounting.mounting import series_members
from periapical_mounting.pilot import Pilot, collision_count, load_pilot
from periapical_mounting.stats import cluster_bootstrap, percentile_interval


def _gain_summary(label, p: Pilot, indices, before, after, draws=5000):
    indices = np.asarray(indices)
    diffs = cluster_bootstrap([p.reader[k] for k in indices],
                              lambda ix: 100 * (after[indices[ix]].mean() - before[indices[ix]].mean()), draws)
    lo, hi = percentile_interval(diffs)
    n = len(indices)
    a, b = int(before[indices].sum()), int(after[indices].sum())
    lines = [f"{label}: {len({p.series[k] for k in indices})} series, {len({p.reader[k] for k in indices})} readers, {n} images",
             f"  Per-image {a}/{n} = {100 * a / n:.1f}%; joint {b}/{n} = {100 * b / n:.1f}%",
             f"  Paired gain {100 * (b - a) / n:.1f} pp; percentile 95% CI [{lo:.1f}, {hi:.1f}]",
             f"  Gained agreement {(~before[indices] & after[indices]).sum()}; "
             f"lost agreement {(before[indices] & ~after[indices]).sum()}"]
    return lines, (a, b, lo, hi)


def duplicate_series(p: Pilot) -> str:
    """Drop whole series in which two images share the decoded pixels, then redo the paired comparison."""
    pixel = [r["pixel_id"] for r in p.rows]
    members = series_members(p.series)
    excluded = {s for s, ix in members.items() if len({pixel[k] for k in ix}) < len(ix)}
    retained = [k for k in range(len(p.rows)) if p.series[k] not in excluded]
    joint = p.joint()
    ref = p.first
    before, after = p.top1 == ref, joint == ref
    lines = ["Protocol: image-weighted first-placement agreement; paired reader-cluster bootstrap,",
             "5000 draws, seed 0, pooling each sampled reader's retained images.",
             "Exclusion criterion fixed before inspecting this sensitivity's outcomes: repeated",
             "decoded pixels within a series. Whole series excluded."]
    for s in sorted(excluded):
        ix = members[s]
        lines.append(f"Excluded series {s}: {len(ix)} images, {len({pixel[k] for k in ix})} distinct pixels.")
    full, _ = _gain_summary("Full pilot (reproduction)", p, np.arange(len(p.rows)), before, after)
    kept, _ = _gain_summary("No within-series pixel repetitions", p, retained, before, after)
    lines += full + kept
    lines += ["This post-hoc sensitivity retains repeated radiographs across series.",
              "Absence of identical pixels does not verify one image per slot or clinical correctness.",
              "The decoder choice and this sensitivity are exploratory, not an independent validation."]
    return "\n".join(lines)


def revision_audit(p: Pilot) -> str:
    """Per-subset gains, collision flags and whole-series agreement on the pilot."""
    top, joint, ref = p.top1, p.joint(), p.first
    before, after = top == ref, joint == ref
    members = series_members(p.series)
    sizes = np.zeros(len(p.rows), dtype=int)
    for ix in members.values():
        sizes[ix] = len(ix)
    score = np.array([r["predicted_score"] for r in p.rows])

    seen, unique = set(), np.zeros(len(p.rows), dtype=bool)
    for k, r in enumerate(p.rows):
        key = (r["predicted_slot"], r["predicted_score"])
        unique[k] = key not in seen
        seen.add(key)
    pixel_seen, pixel_unique = set(), []
    for r in p.rows:
        pixel_unique.append(r["pixel_id"] not in pixel_seen)
        pixel_seen.add(r["pixel_id"])
    lines = [f"Pixel-identity unique images={len(pixel_seen)}; "
             f"pixel-based retained mask equals score-proxy mask={np.array_equal(pixel_unique, unique)}."]
    for label, mask in [("all", np.ones(len(p.rows), dtype=bool)),
                        ("unique radiographs, original-series decoding", unique),
                        ("complete", sizes == 14), ("partial", sizes < 14)]:
        ix = np.flatnonzero(mask)
        diff = cluster_bootstrap([p.reader[k] for k in ix],
                                 lambda j: after[ix[j]].mean() - before[ix[j]].mean(), 5000)
        lo, hi = percentile_interval(diff * 100)
        lines.append(f"{label}: n={mask.sum()}, per-image={before[mask].sum()}/{mask.sum()} "
                     f"({before[mask].mean() * 100:.1f}%), joint={after[mask].sum()}/{mask.sum()} "
                     f"({after[mask].mean() * 100:.1f}%), gain={(after[mask].mean() - before[mask].mean()) * 100:.1f} pp "
                     f"[reader-bootstrap 95% {lo:.1f}, {hi:.1f}]")
    flags = collision_count(p)
    n_flags, collision = flags["flagged"], flags["mask"]
    lowest = np.argsort(score)[:n_flags]
    lines.append(f"Collision flags {n_flags}: {(~before & collision).sum()} disagreements; "
                 f"equal-budget lowest scores {(~before[lowest]).sum()} disagreements.")
    lines.append("Pilot first placements with repeated reference slots: "
                 f"{sum(len(set(ref[ix])) < len(ix) for ix in members.values())}")
    c0 = np.array([before[ix].sum() for ix in members.values()])
    c1 = np.array([after[ix].sum() for ix in members.values()])
    ns = np.array([len(ix) for ix in members.values()])
    lines.append(f"Whole-series exact first-placement agreement: {(c0 == ns).sum()}/{len(ns)} "
                 f"-> {(c1 == ns).sum()}/{len(ns)}; series improved={(c1 > c0).sum()}, "
                 f"unchanged={(c1 == c0).sum()}, worsened={(c1 < c0).sum()}.")
    lines.append("Per-slot point estimates have only 15-22 images and are descriptive.")
    return "\n".join(lines)


def assigned_distinct(p: Pilot) -> bool:
    """True when the joint assignment gives every image of a series a different slot."""
    joint = p.joint()
    return all(len(set(joint[ix])) == len(ix) for ix in series_members(p.series).values())


def run(variant: str = "seed0") -> str:
    p = load_pilot(variant)
    return duplicate_series(p) + "\n\n" + revision_audit(p)
