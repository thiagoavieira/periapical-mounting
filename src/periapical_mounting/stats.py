"""Small statistical helpers: Wilson interval, percentile bootstrap over clusters, kappa."""
import math

import numpy as np
from sklearn.metrics import cohen_kappa_score

from periapical_mounting.constants import SLOTS


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float]:
    """Proportion and Wilson score interval; images are treated as independent."""
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, centre - half, centre + half


def kappa(reference, predicted) -> float:
    """Cohen's kappa over the 14 slots."""
    return float(cohen_kappa_score(list(reference), list(predicted), labels=SLOTS))


def cluster_members(cluster_ids) -> dict:
    """Indices of each cluster, keyed by cluster id in sorted order."""
    members: dict = {}
    for k, c in enumerate(cluster_ids):
        members.setdefault(c, []).append(k)
    return {c: members[c] for c in sorted(members)}


def percentile_interval(draws, level: float = 95.0) -> tuple[float, float]:
    tail = (100 - level) / 2
    lo, hi = np.percentile(draws, [tail, 100 - tail])
    return float(lo), float(hi)


def cluster_bootstrap(cluster_ids, statistic, draws: int = 5000, seed: int = 0):
    """Resample clusters with replacement; `statistic` maps an index list to a float or tuple."""
    members = cluster_members(cluster_ids)
    keys = list(members)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.choice(keys, len(keys), replace=True)
        out.append(statistic([k for c in pick for k in members[c]]))
    return np.array(out)
