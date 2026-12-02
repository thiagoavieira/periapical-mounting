"""Joint slot assignment: images of one series get distinct slots maximizing the summed log-probability.

The classifier scores every image alone, so two images of a series can receive the same slot.
Given the probabilities of a series (rows = images, columns = slots), the Hungarian algorithm
picks one distinct slot per image with the highest total log-probability.
"""
import collections

import numpy as np
from scipy.optimize import linear_sum_assignment

from periapical_mounting.constants import SLOTS

EPS = 1e-12


def assign_series(probs: np.ndarray) -> np.ndarray:
    """Distinct slot index per image of one series (needs at most 14 images)."""
    rows, cols = linear_sum_assignment(-np.log(np.clip(probs, EPS, 1.0)))
    out = np.empty(len(probs), dtype=int)
    out[rows] = cols
    return out


def series_members(series_ids) -> dict:
    members = collections.defaultdict(list)
    for k, s in enumerate(series_ids):
        members[s].append(k)
    return dict(members)


def assign_all(probs: np.ndarray, series_ids) -> np.ndarray:
    """Joint assignment of every series; the result is aligned with `probs`."""
    out = np.empty(len(probs), dtype=int)
    for ix in series_members(series_ids).values():
        out[ix] = assign_series(probs[ix])
    return out


def pseudo_series_gain(probs: np.ndarray, truth: np.ndarray, groups, draws: int = 200, seed: int = 0) -> dict:
    """Held-out check with true labels.

    One pseudo-series per patient group: a random image of each region present in the group (groups
    with a single region are skipped), repeated `draws` times. Returns accuracy before and after
    joint assignment for every draw.
    """
    by_group = collections.defaultdict(lambda: collections.defaultdict(list))
    for k, g in enumerate(groups):
        by_group[g][int(truth[k])].append(k)
    rng = np.random.default_rng(seed)
    before, after, n_images, sizes = [], [], [], []
    for _ in range(draws):
        hit0 = hit1 = n = 0
        for regions in by_group.values():
            ix = [int(rng.choice(v)) for v in regions.values()]
            if len(ix) < 2:
                continue
            hit0 += int((probs[ix].argmax(1) == truth[ix]).sum())
            hit1 += int((assign_series(probs[ix]) == truth[ix]).sum())
            n += len(ix)
            sizes.append(len(ix))
        before.append(hit0 / n)
        after.append(hit1 / n)
        n_images.append(n)
    return {"before": np.array(before), "after": np.array(after), "n_images": n_images,
            "sizes": sizes, "n_groups": len(by_group)}


def slot_index(names) -> np.ndarray:
    return np.array([SLOTS.index(s) for s in names])
