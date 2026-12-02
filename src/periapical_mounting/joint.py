"""Report on the joint slot assignment, on the blind pilot (part A) and on held-out pseudo-series (part B)."""
import numpy as np

from periapical_mounting.constants import SLOTS
from periapical_mounting.heldout_data import images, probabilities
from periapical_mounting.mounting import pseudo_series_gain, series_members
from periapical_mounting.pilot import Pilot, agreement, load_pilot
from periapical_mounting.stats import cluster_bootstrap, kappa, percentile_interval


def _names(idx):
    return [SLOTS[k] for k in idx]


def part_a(p: Pilot, draws: int = 5000) -> list[str]:
    top, joint = p.top1, p.joint()
    stored = [SLOTS.index(r["predicted_slot"]) for r in p.rows]
    same = int((top == np.array(stored)).sum())
    score_gap = np.abs(p.probs.max(1) - np.array([r["predicted_score"] for r in p.rows])).max()
    lines = [f"[A] reproduction: same slot as stored {same}/{len(top)}, max |score - stored score| = {score_gap:.2e}"]
    changed = int((top != joint).sum())
    for col, ref in (("first_placed_slot", p.first), ("final_slot", p.final)):
        a0, a1 = agreement(top, ref), agreement(joint, ref)
        k0, k1 = kappa(_names(ref), _names(top)), kappa(_names(ref), _names(joint))
        fixed = int(((top != ref) & (joint == ref)).sum())
        broke = int(((top == ref) & (joint != ref)).sum())
        diff = cluster_bootstrap(p.reader, lambda ix: agreement(joint, ref, ix) - agreement(top, ref, ix), draws)
        lo, hi = percentile_interval(diff)
        lines.append(f"[A] vs {col}: per-image {a0:.3f} (kappa {k0:.3f}) -> joint {a1:.3f} (kappa {k1:.3f}); "
                     f"images changed {changed}, fixed {fixed}, broken {broke}; difference {a1 - a0:+.3f} "
                     f"(95% CI {lo:+.3f} to {hi:+.3f}, bootstrap over readers)")
    members = series_members(p.series)
    for label, keep in (("complete", lambda ix: len(ix) == 14), ("partial", lambda ix: len(ix) < 14)):
        ix = [k for m in members.values() if keep(m) for k in m]
        lines.append(f"[A] {label} series ({len(ix)} images): per-image {agreement(top, p.first, ix):.3f} "
                     f"-> joint {agreement(joint, p.first, ix):.3f}")
    return lines


def part_b(variant: str, draws: int = 200, results=None) -> str:
    probs = probabilities(variant, results)
    meta = images("region", results)
    held = meta[meta.partition == "test"].reset_index(drop=True)
    assert held.image_id.tolist() == probs.image_id.tolist(), "held-out rows out of order"
    truth = np.array([SLOTS.index(a) for a in held.area])
    out = pseudo_series_gain(probs[SLOTS].to_numpy(dtype=np.float32), truth, held.group_id.tolist(), draws)
    gain = out["after"] - out["before"]
    return (f"[B] held-out pseudo-series ({out['n_groups']} patient groups, series of 2 to 14 slots, median "
            f"{int(np.median(out['sizes']))}, about {int(np.mean(out['n_images']))} images per draw, {draws} draws): "
            f"accuracy per-image {out['before'].mean():.4f} -> joint {out['after'].mean():.4f}, gain {gain.mean():+.4f} "
            f"(2.5-97.5% over draws {np.percentile(gain, 2.5):+.4f} to {np.percentile(gain, 97.5):+.4f})")


def by_slot_lines(p: Pilot) -> list[str]:
    from periapical_mounting.pilot import slot_table
    lines = []
    for r in slot_table(p):
        lines.append(f"{r['slot']:6s} n={r['n']:2d} per-image {r['agree_indep']}/{r['n']} joint {r['agree_joint']}/{r['n']}")
    first, top, joint = p.column("first_placed_slot"), _names(p.top1), _names(p.joint())
    is_pm = lambda s: s.startswith("PM")  # noqa: E731
    is_m = lambda s: s[0] == "M"  # noqa: E731
    same_side = lambda a, b: a[-2:] == b[-2:]  # noqa: E731
    for name, pred in (("per-image", top), ("joint", joint)):
        pm_m = sum(is_pm(f) and is_m(q) and same_side(f, q) for f, q in zip(first, pred))
        m_pm = sum(is_m(f) and is_pm(q) and same_side(f, q) for f, q in zip(first, pred))
        lines.append(f"{name}: disagreements {sum(f != q for f, q in zip(first, pred))}; premolar placed, "
                     f"molar predicted {pm_m}; molar placed, premolar predicted {m_pm}")
    return lines


def run(variant: str = "seed0") -> str:
    p = load_pilot(variant)
    held_variant = "region" if variant == "seed0" else f"region_{variant}"
    lines = part_a(p) + [part_b(held_variant)] + [""] + by_slot_lines(p)
    return "\n".join(lines)

