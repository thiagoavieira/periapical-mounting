import csv
import json

import numpy as np
import pytest

from periapical_mounting import cli
from periapical_mounting.config import load_config
from periapical_mounting.mounting import assign_series, pseudo_series_gain
from periapical_mounting.splits import UnionFind, make_split
from periapical_mounting.stats import wilson


def test_assignment_resolves_a_collision():
    probs = np.full((2, 14), 0.01)
    probs[0, 3], probs[1, 3] = 0.9, 0.6
    probs[1, 5] = 0.3
    assert list(probs.argmax(1)) == [3, 3]
    out = assign_series(probs)
    assert out[0] == 3 and out[1] == 5


def test_assignment_is_distinct_for_random_series():
    rng = np.random.default_rng(1)
    for n in (2, 7, 14):
        p = rng.dirichlet(np.ones(14), size=n)
        assert len(set(assign_series(p))) == n


def test_pseudo_series_never_loses_on_perfect_scores():
    truth = np.array([0, 1, 2, 3, 0, 1])
    probs = np.eye(14)[truth] * 0.9 + 0.1 / 14
    out = pseudo_series_gain(probs, truth, ["a", "a", "a", "a", "b", "b"], draws=5)
    assert (out["after"] == out["before"]).all()


def test_wilson_interval():
    p, lo, hi = wilson(15, 15)
    assert p == 1.0 and lo == pytest.approx(0.7961, abs=1e-4) and hi == 1.0


def test_union_find():
    uf = UnionFind()
    uf.union("a", "b")
    uf.union("b", "c")
    assert uf.find("a") == uf.find("c") != uf.find("d")


def test_make_split_keeps_groups_apart(tmp_path):
    cfg = load_config("region")
    rows = []
    for patient in range(120):
        for slot in cfg.classes[:6]:
            rows.append({"path": f"{slot}/{patient}_{slot}.jpg", "area": slot, "adequacy": "adequate",
                         "patient": f"P{patient}"})
    manifest = tmp_path / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    near = tmp_path / "near.csv"
    near.write_text("pat_i,pat_j,dist\nP0,P1,3\nP1,P2,5\nP3,P4,9\n")
    summary = make_split(manifest, tmp_path / "out", cfg, near)
    assert summary["neardup_pairs_merged"] == 2
    folds = json.loads((tmp_path / "out" / "folds.json").read_text())
    with open(tmp_path / "out" / "cv_set.csv") as fh:
        cv = list(csv.DictReader(fh))
    for f in folds.values():
        assert not {cv[i]["group"] for i in f["train"]} & {cv[i]["group"] for i in f["val"]}
    groups = {r["patient"]: r["group"] for r in cv}
    assert len({groups[p] for p in ("P0", "P1", "P2") if p in groups}) <= 1


def test_every_command_has_help(capsys):
    parser = cli.build_parser()
    names = parser._subparsers._group_actions[0].choices
    for expected in ("split", "cv-selection", "heldout", "pilot-agreement", "joint-assignment", "sensitivity",
                     "onnx-parity", "latency", "figures", "train", "run-matrix", "probabilities"):
        assert expected in names
        with pytest.raises(SystemExit):
            parser.parse_args([expected, "--help"])


def test_heavy_modules_import_cleanly():
    import periapical_mounting.aggregate  # noqa: F401
    import periapical_mounting.serving  # noqa: F401
