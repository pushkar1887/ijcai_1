"""Direction A checks: a shared shift cancels in the peer contrast, a local one does not; marginal score tails."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import local_shared as ls  # noqa: E402


def test_peer_cancels_shared_not_local():
    rng = np.random.default_rng(0)
    cal, s = rng.normal(size=(500, 4)), rng.normal(size=(50, 4))
    cal = np.tile(cal[:, :1], 4) * 0 + cal
    iqr = np.percentile(cal, 75, 0) - np.percentile(cal, 25, 0)
    c0, _ = ls.peer(s, cal)
    shared, _ = ls.peer(s + 7 * iqr, cal)
    assert np.allclose(c0, shared)
    loc = s.copy()
    loc[:, 2] += 7 * iqr[2]
    c1, _ = ls.peer(loc, cal)
    assert np.allclose(c1[:, 2] - c0[:, 2], 7)
    s[0, 1] = np.nan
    c2, _ = ls.peer(s, cal)
    assert np.isnan(c2[0, 1]) and np.isfinite(c2[0, [0, 2, 3]]).all()


def test_marg_score_sees_gain_stuck_and_ignores_padding():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(400, 2, 3, 32))
    W[:, 1, 2] = 0
    mask = np.array([[1, 1, 1], [1, 1, 0]], bool)
    norm = ls.marg_fit(W)
    base = ls.marg_score(W, norm, mask)
    stuck, gain = W.copy(), W.copy()
    stuck[:, 0, 1] = 0.1
    gain[:, 0] *= 3
    assert np.median(ls.marg_score(stuck, norm, mask)[:, 0]) > np.quantile(base[:, 0], 0.99)
    assert np.median(ls.marg_score(gain, norm, mask)[:, 0]) > np.quantile(base[:, 0], 0.99)
    pad = W.copy()
    pad[:, 1, 2] = 50
    assert np.allclose(ls.marg_score(pad, norm, mask), base)


def test_count_table():
    t = ls.count_table(np.array([[1, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 1]], bool))
    assert t["by_count"] == [0.25] * 4 and abs(t["shared_given_any"] - 2 / 3) < 1e-12
