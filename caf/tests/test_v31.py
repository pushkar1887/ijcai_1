"""ERASE v3.1: explaining away in pairwise evidence, and the weighted e-value merge."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from caf.decode.erase import _merge, erase_v3  # noqa: E402


def _run(pl, M, explain, T=200, alpha=0.01, beta=0.05):
    """Constant pairwise log e-values pl (M, M) for T steps; uninformative state likelihoods."""
    K = 2
    s = np.ones((1, T, M, K))
    A = np.array([[0.99, 0.01], [0.01, 0.99]])
    P = np.broadcast_to(pl, (1, T, M, M)).copy()
    return erase_v3(s, A, math.log(1000), alpha=alpha, beta=beta, use_z=False, pair_loge=P, explain_away=explain)


def test_explained_evalue_valid():
    """f(e) = e / (1 - p + p e) keeps E <= 1 for any p (concave, increasing, f(1) = 1)."""
    rng = np.random.default_rng(0)
    u = rng.random(200000)
    e = 0.5 / np.sqrt(u)                                   # conformal-style e-values, E[e] = 1
    for p in (0.01, 0.2, 0.5, 0.9):
        assert (e / (1 - p + p * e)).mean() <= e.mean() + 1e-9


def test_merge_weights():
    a, b = np.array([0.3, -1.0, 4.0]), np.array([2.0, 0.5, -3.0])
    assert np.array_equal(_merge(a, b, 0.5), np.logaddexp(a, b) - np.log(2.0))     # v3 formula, bit for bit
    assert np.allclose(_merge(a, b, 0.2), np.log(0.8 * np.exp(a) + 0.2 * np.exp(b)))


def test_symmetric_pair_fixed_point():
    """M_avail = 2, persistent strong symmetric evidence: v3 drives both pi to ~1; v3.1 settles at the
    derived fixed point 1 / (1 + sqrt(beta)) (plan, 'Known limit')."""
    pl = np.array([[np.nan, 12.0], [12.0, np.nan]])
    beta = 0.05
    p3 = _run(pl, 2, False, beta=beta)["pi"][0, -1]
    p31 = _run(pl, 2, True, beta=beta)["pi"][0, -1]
    assert (p3 > 0.99).all()
    assert np.allclose(p31, 1 / (1 + math.sqrt(beta)), atol=0.03), p31


def test_single_fault_still_isolated():
    """M = 3, sensor 0 disagrees with both partners, 1 and 2 agree: v3.1 still blames 0 alone."""
    pl = np.array([[np.nan, 3.0, 3.0], [3.0, np.nan, -1.0], [3.0, -1.0, np.nan]])
    pi = _run(pl, 3, True)["pi"][0, -1]
    assert pi[0] > 0.9 and pi[1] < 0.2 and pi[2] < 0.2, pi


def test_all_pairs_disagree_is_damped():
    """Every pair disagrees (a whole-subject mismatch): explaining away shrinks the CUSUM increments."""
    pl = np.full((3, 3), 2.0)
    np.fill_diagonal(pl, np.nan)
    g3 = _run(pl, 3, False)["loge"][0, 20:].mean()
    g31 = _run(pl, 3, True)["loge"][0, 20:].mean()
    assert g31 < 0.5 * g3, (g3, g31)
