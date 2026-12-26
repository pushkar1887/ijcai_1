"""E2 diagnosis helpers on made-up data only (the diagnosis reads HuGaDB and LBNL once, by caf/exp/diag_e2.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


def test_auc_counts_ties_as_half():
    import diag_e2_test as t
    assert t.auc([3, 4], [1, 2]) == 1.0 and t.auc([1, 2], [3, 4]) == 0.0
    assert t.auc([1, 1], [1, 1]) == 0.5 and abs(t.auc([2, 1], [1, 0]) - 0.875) < 1e-12
    assert np.isnan(t.auc([np.nan], [1.0])) and t.sep(0.2) == 0.8


def test_cut_choice_at_measured_false_blame():
    import diag_e2_test as t
    fb = np.array([0.30, 0.10, 0.05, 0.0])
    val = np.array([0.9, 0.4, 0.6, 0.1])
    assert t.best(fb, val) == 0.6 and t.sensitive(fb) == 1                  # best share at fb <= 0.10; most sensitive cut = largest such fb
    assert t.best(np.array([0.5]), np.array([1.0])) == 0.0 and t.sensitive(np.array([0.5])) is None


def test_own_names():
    import diag_e2_test as t
    assert t.own_name("between4_p95") == "log rotation energy (p95)" and t.own_name("inside1_med") == "turn (med)"
    assert t.own_name("copy1_med") == "gyro copy (med)"


def test_parts_evidence_adds_up_to_the_score():
    """parts_ev rebuilds Fit.score from per-part evidence (fisher), on a tiny made-up field."""
    import diag_e2
    from caf import core
    from caf.fields.linear import Linear
    g = np.random.default_rng(0)

    def batch(n, T=12):
        x = g.normal(size=(n, T, 3))
        x[..., 2] = x[..., 0] + 0.1 * g.normal(size=(n, T))
        A = np.concatenate([x, np.ones((n, T, 1))], -1)
        return dict(A=A[None], ok=np.ones((n, T), bool), own={"inside": g.normal(size=(n, T, 3, 1))})
    data = {w: batch(6) for w in range(5)}
    fd = Linear(data, 3, [np.arange(3)[:, None]], [np.arange(3)[:, None]], (), 2, ("between", "inside"), floor={"between": 1e-6, "inside": 0.02})
    opt = core.Options(kinds=("between", "inside"), windows=(1, 2), wait=1, smax=1, gate=True, clear=0.5, q=0.95, recheck=True,
                       shape="window", qw=0.99, combine="fisher")
    v = core.Vouch(fd, list(range(5)), opt)
    b = batch(4)
    ev, B, S, zs = diag_e2.parts_ev(v.one, b)
    assert np.array_equal(S, v.one.score(b)) and np.allclose(ev.sum(0), B) and len(zs) == len(v.one.parts)
