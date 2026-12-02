"""Recompute the numbers reported in the paper from results/ (CPU, no images)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from periapical_mounting import heldout, joint, pilot, selection, sensitivity
from periapical_mounting.constants import SLOTS
from periapical_mounting.heldout_data import images, predictions
from periapical_mounting.paths import results_dir


def macro_f1(variant, seed=0):
    p = predictions(variant, seed)
    return f1_score(p.y_true, p.y_pred, average="macro")


def test_heldout_macro_f1_per_seed():
    scores = [macro_f1("region", s) for s in range(3)]
    assert scores[0] == pytest.approx(0.8775, abs=5e-5)
    assert np.mean(scores) == pytest.approx(0.882, abs=5e-4)
    assert np.std(scores, ddof=1) == pytest.approx(0.007, abs=5e-4)


def test_heldout_runs_table_matches_predictions():
    runs = pd.read_csv(results_dir() / "heldout" / "runs.csv")
    for _, r in runs.iterrows():
        assert macro_f1(r.variant, int(r.seed)) == pytest.approx(r.test_macro_f1, abs=1e-9)


def test_grouped_validation_and_quality():
    assert macro_f1("region_val_grouped") == pytest.approx(0.8847, abs=5e-5)
    assert macro_f1("quality") == pytest.approx(0.7302, abs=5e-5)


def test_confusion_matrix_of_seed0():
    cm = pd.read_csv(results_dir() / "heldout" / "confusion_region_seed0.csv", index_col=0)
    assert cm.to_numpy().sum() == 624
    assert np.trace(cm.to_numpy()) == 550
    assert len(predictions("region", 0)) == 624


def test_group_bootstrap_interval():
    f1, lo, hi, n_groups = heldout.group_bootstrap(predictions("region", 0))
    assert n_groups == 112
    assert (round(lo, 3), round(hi, 3)) == (0.844, 0.900)


def test_error_structure_and_quality_accuracy():
    lines = "\n".join(heldout.split_audit())
    assert "total=74, opposite-side=15, cross-arch=9, cross-arch inadequate=7" in lines
    assert "correct=389/421" in lines and "correct=161/203" in lines
    assert "eligible groups=62" in lines


def test_pilot_agreement_and_kappa():
    p = pilot.load_pilot()
    assert len(p.rows) == 257 and len(set(p.reader)) == 11 and len(set(p.series)) == 24
    assert int((p.top1 == p.first).sum()) == 213          # 82.9%
    assert int((p.joint() == p.first).sum()) == 227        # 88.3%
    assert int((p.top1 == p.final).sum()) == 221
    table = {(r["reference"], r["mode"]): r for r in pilot.agreement_table(p, draws=200)}
    assert table["first_placed_slot", "per-image"]["kappa"] == pytest.approx(0.816, abs=5e-4)
    assert table["first_placed_slot", "joint"]["kappa"] == pytest.approx(0.874, abs=5e-4)
    assert table["final_slot", "joint"]["kappa"] == pytest.approx(0.904, abs=5e-4)


def test_stored_prediction_is_top1_of_cached_probabilities():
    p = pilot.load_pilot()
    assert [SLOTS[k] for k in p.top1] == p.column("predicted_slot")
    assert np.abs(p.probs.max(1) - [r["predicted_score"] for r in p.rows]).max() < 1e-5


def test_joint_gain_and_changes():
    p = pilot.load_pilot()
    top, jnt, ref = p.top1, p.joint(), p.first
    assert int((top != jnt).sum()) == 24
    assert int(((top != ref) & (jnt == ref)).sum()) == 19
    assert int(((top == ref) & (jnt != ref)).sum()) == 5
    lines = joint.part_a(p, draws=500)
    assert "+0.054" in lines[1]


def test_collision_counts():
    p = pilot.load_pilot()
    assert pilot.collision_count(p)["flagged"] == 47
    text = sensitivity.revision_audit(p)
    assert "Collision flags 47: 25 disagreements; equal-budget lowest scores 19 disagreements." in text
    assert "4/24 -> 9/24; series improved=11, unchanged=12, worsened=1" in text
    assert sensitivity.assigned_distinct(p)


def test_duplicate_series_sensitivity():
    text = sensitivity.duplicate_series(pilot.load_pilot())
    assert "Per-image 213/257 = 82.9%; joint 227/257 = 88.3%" in text
    assert "Per-image 201/243 = 82.7%; joint 215/243 = 88.5%" in text
    assert "percentile 95% CI [1.8, 8.9]" in text


@pytest.mark.slow
def test_heldout_pseudo_series():
    line = joint.part_b("region")
    assert "per-image 0.8854 -> joint 0.9403, gain +0.0549" in line


def test_cv_selection():
    runs, _ = selection.load()
    f1 = selection.per_fold(runs, "val_macro_f1")
    assert f1["convnext_tiny__aug"].mean() == pytest.approx(0.8911, abs=5e-5)
    fn = selection.friedman_nemenyi(f1)
    assert fn["chi2"] == pytest.approx(19.86, abs=5e-3)
    assert fn["cd"] == pytest.approx(3.37, abs=5e-3)
    assert fn["avg_ranks"]["convnext_tiny__aug"] == pytest.approx(1.6)


def test_split_is_grouped():
    meta = images("region")
    assert len(meta) == 4297 and (meta.partition == "test").sum() == 624
    test_groups = set(meta[meta.partition == "test"].group_id)
    assert not test_groups & set(meta[meta.partition == "cv"].group_id)
    cv = meta[meta.partition == "cv"]
    by_fold = cv.groupby("fold").group_id.apply(set)
    for a in by_fold.index:
        for b in by_fold.index:
            if a < b:
                assert not by_fold[a] & by_fold[b]
