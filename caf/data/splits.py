"""Subject-wise splits and a train-only normaliser (plan §9.2, X0 step 4).

Rules enforced here:
- a subject (or patient / simulation run) appears in exactly one of train / val / test per fold;
- normalisation statistics are fitted on training data only.
"""
from __future__ import annotations

import json

import numpy as np


def loso_folds(subjects, val_offset=1):
    """Leave-one-subject-out folds. The validation subject is the next subject (cyclically)."""
    subs = sorted(subjects)
    if len(subs) < 3:
        raise ValueError("LOSO with a validation subject needs at least 3 subjects")
    folds = []
    for i, s in enumerate(subs):
        v = subs[(i + val_offset) % len(subs)]
        folds.append({"test": [s], "val": [v], "train": [x for x in subs if x not in (s, v)]})
    return folds


def grouped_stratified_kfold(groups, labels, k=5, seed=0):
    """k folds over whole groups, balancing label counts greedily.

    groups : group id per item (patient, record, run); a group never straddles two folds
    labels : integer label per item (used only for balancing)
    Returns a list of k arrays of group ids (the test groups of each fold).
    """
    groups = np.asarray(groups)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    ug = np.unique(groups)
    counts = np.stack([(labels[groups == g][:, None] == classes[None]).sum(0) for g in ug])
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ug))
    order = order[np.argsort(-counts[order].sum(1), kind="stable")]   # big groups first
    target = counts.sum(0) / k
    fold_counts = np.zeros((k, len(classes)))
    assign = {}
    for gi in order:
        cost = [np.abs(fold_counts[f] + counts[gi] - target).sum() - np.abs(fold_counts[f] - target).sum()
                for f in range(k)]
        f = int(np.argmin(cost))
        fold_counts[f] += counts[gi]
        assign[ug[gi]] = f
    return [np.array([g for g in ug if assign[g] == f]) for f in range(k)]


def check_folds(folds, all_ids=None):
    """Raise if any fold reuses an id across train / val / test. For LOSO-style folds,
    also check that every id is tested exactly once."""
    tested = []
    for i, fd in enumerate(folds):
        parts = {key: set(map(str, fd.get(key, []))) for key in ("train", "val", "test")}
        for a in parts:
            for b in parts:
                if a < b and parts[a] & parts[b]:
                    raise AssertionError(f"fold {i}: {a} and {b} share {sorted(parts[a] & parts[b])}")
        if all_ids is not None:
            union = parts["train"] | parts["val"] | parts["test"]
            if union != set(map(str, all_ids)):
                raise AssertionError(f"fold {i} does not cover all ids")
        tested += list(parts["test"])
    if all_ids is not None and sorted(tested) != sorted(map(str, all_ids)):
        raise AssertionError("not every id is tested exactly once")
    return True


class Normalizer:
    """Per-feature z-scoring with statistics from training data only (NaN-aware).
    Features are the last axis."""

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, float)
        self.std = None if std is None else np.asarray(std, float)

    def fit(self, X):
        X = np.asarray(X, float).reshape(-1, np.shape(X)[-1])
        self.mean = np.nanmean(X, 0)
        sd = np.nanstd(X, 0)
        self.std = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, float) - self.mean) / self.std

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @staticmethod
    def from_dict(d):
        return Normalizer(d["mean"], d["std"])


def save_json(obj, path):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv)


def load_json(path):
    with open(path) as fh:
        return json.load(fh)
