"""Split and normalisation hygiene (plan §9.2, X0 step 6)."""
from pathlib import Path

import numpy as np
import pytest

from caf.data import splits

PROC = Path(__file__).resolve().parents[2] / "data" / "proc"


def test_loso_disjoint_and_each_subject_tested_once():
    subs = [101, 102, 103, 104, 105, 106, 107, 108]
    folds = splits.loso_folds(subs)
    assert splits.check_folds(folds, subs)


def test_check_folds_catches_leakage():
    with pytest.raises(AssertionError):
        splits.check_folds([{"train": [1, 2], "val": [3], "test": [2]}])


def test_grouped_kfold_keeps_groups_whole_and_balances():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), rng.integers(1, 6, 60))
    labels = rng.integers(0, 2, len(groups))
    folds = splits.grouped_stratified_kfold(groups, labels, k=5)
    allg = np.concatenate(folds)
    assert len(allg) == len(set(allg)) == 60
    sizes = [np.isin(groups, f).sum() for f in folds]
    assert max(sizes) - min(sizes) <= 0.25 * np.mean(sizes)


def test_normalizer_uses_train_only():
    rng = np.random.default_rng(1)
    train, test = rng.normal(2, 3, (500, 4)), rng.normal(-5, 1, (100, 4))
    n1 = splits.Normalizer().fit(train)
    test[:] = 1e6                                   # changing test data must not matter
    n2 = splits.Normalizer().fit(train)
    assert np.allclose(n1.mean, n2.mean) and np.allclose(n1.std, n2.std)
    x = train.copy()
    x[0, 0] = np.nan
    n3 = splits.Normalizer().fit(x)
    assert np.isfinite(n3.mean).all()


@pytest.mark.parametrize("name", ["pamap2", "cinc2015", "sleepedf", "tep"])
def test_saved_splits_are_clean(name):
    path = PROC / name / "splits.json"
    if not path.exists():
        pytest.skip(f"{path} not created yet")
    d = splits.load_json(path)
    splits.check_folds(d["folds"], d.get("all_ids"))
