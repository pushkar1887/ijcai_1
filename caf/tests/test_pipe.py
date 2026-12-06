"""Pipeline pieces added in X2: conformal e-values (Mondrian, ties), tempering, pairwise-minimum isolation."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from caf import pipe  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402


def test_conformal_mean_one_exchangeable():
    rng = np.random.default_rng(0)
    cal, test = rng.standard_normal((3000, 2)), rng.standard_normal((20000, 2))
    m = np.exp(pipe.conformal_loge(test, cal)).mean()
    assert abs(m - 1.0) < 0.05, m


def test_conformal_mondrian_mean_one_with_group_shift():
    """Scores whose level depends on a group: pooled calibration is biased per group, Mondrian is not."""
    rng = np.random.default_rng(1)
    gc, gt = rng.integers(3, size=(3000, 1)), rng.integers(3, size=(20000, 1))
    cal = rng.standard_normal((3000, 1)) + 2.0 * gc
    test = rng.standard_normal((20000, 1)) + 2.0 * gt
    mon = np.exp(pipe.conformal_loge(test, cal, groups=gt, cal_groups=gc))
    pooled = np.exp(pipe.conformal_loge(test, cal))
    hi = gt[:, 0] == 2
    assert abs(mon[hi].mean() - 1.0) < 0.08
    assert pooled[hi].mean() > 1.5                   # pooled calibration inflates evidence in group 2


def test_conformal_ties_do_not_create_evidence():
    rng = np.random.default_rng(2)
    cal = np.zeros((1000, 1)) + 1e-7 * rng.standard_normal((1000, 1))
    test = np.zeros((5000, 1)) + 1e-7 * rng.standard_normal((5000, 1))
    m = np.exp(pipe.conformal_loge(test, cal)).mean()
    assert abs(m - 1.0) < 0.06, m


def test_temper_factor():
    rng = np.random.default_rng(3)
    x = np.zeros((20000, 1))
    for t in range(1, len(x)):
        x[t] = 0.6 * x[t - 1] + rng.standard_normal()
    f, rho = pipe.temper_factor(x)
    assert abs(rho - 0.6) < 0.03 and abs(f - 0.4 / 1.6) < 0.02


def test_pairwise_minimum_isolates_one_faulty_channel():
    """Channel 2 is misaligned with both partners (pairs (2,0), (2,1), (0,2), (1,2) carry evidence), while
    0 and 1 agree. The minimum over partners flags only channel 2."""
    n, T, M, K = 50, 40, 3, 4
    s = np.ones((n, T, M, K))
    pl = np.full((n, T, M, M), -0.5)
    for m in range(M):
        pl[:, :, m, m] = np.nan
    pl[:, 10:, 2, :2] = 2.0
    pl[:, 10:, :2, 2] = 2.0
    A = np.full((K, K), 0.01)
    np.fill_diagonal(A, 0.97)
    o = erase_v3(s, A, math.log(100), use_z=False, pair_loge=pl)
    pi = o["pi"][:, -1]
    assert (pi[:, 2] > 0.9).all() and (pi[:, :2] < 0.05).all()
    # with only two channels the pairwise evidence is symmetric: both are suspected (T3c)
    o2 = erase_v3(s[:, :, :2], A, math.log(100), use_z=False, pair_loge=np.where(np.isnan(pl[:, :, :2, :2]), np.nan, 2.0))
    assert np.allclose(o2["pi"][:, -1, 0], o2["pi"][:, -1, 1])


def test_risk_at_80_exact_coverage_with_ties():
    """Saturated (tied) beliefs must not let a method keep more than 80% of the windows."""
    n, K = 1000, 3
    lab = np.zeros(n, int)
    belief = np.zeros((n, K))
    belief[:, 0] = 1.0                                   # every window tied at confidence 1
    belief[:300] = [0.0, 1.0, 0.0]                       # 30% wrong, also at confidence 1
    r = pipe.eval_beliefs(lab, belief, np.zeros((n, 2), bool), K)
    assert abs(r["risk@80%"] - 0.3) < 0.06              # random 80% subset keeps the error rate


def test_erased_channel_gets_no_calibrated_z_evidence():
    rng = np.random.default_rng(5)
    n, M, K = 60, 3, 4
    s = rng.uniform(0.5, 1.5, (n, M, K))
    s /= (s * 0.25).sum(-1, keepdims=True)
    erased = np.zeros((n, M), bool)
    erased[20:40, 1] = True
    s[erased] = 1.0
    A = np.full((K, K), 0.02)
    np.fill_diagonal(A, 0.94)
    cal = rng.standard_normal((500, M))                  # calibration with a non-zero median
    out = pipe.run_decoders(s, A, np.full(K, 0.25), erased, 5.0, z_cal=cal, erased=erased)
    assert np.allclose(out["ERASE v3 (z)"]["loge"][20:40, 1], 0.0)


def test_pairwise_flagged_partner_and_all_nan_rows():
    n, T, M, K = 10, 20, 3, 2
    s = np.ones((n, T, M, K))
    pl = np.full((n, T, M, M), 1.5)
    for m in range(M):
        pl[:, :, m, m] = np.nan
    pi_exo = np.zeros((n, T, M))
    pi_exo[:, :, 2] = 1.0                                # sensor 2 hard-flagged: not a partner
    pl[:, :, 0, 1] = -1.0                                # 0 agrees with 1
    A = np.array([[0.95, 0.05], [0.05, 0.95]])
    o = erase_v3(s, A, 5.0, use_z=False, pair_loge=pl, pi_exo=pi_exo)
    assert np.allclose(o["loge"][:, :, 0], -1.0)        # min over the remaining partner {1}
    pl_nan = np.full((n, T, M, M), np.nan)
    o2 = erase_v3(s, A, 5.0, use_z=False, pair_loge=pl_nan)
    assert np.allclose(o2["loge"], 0.0) and np.isfinite(o2["belief"]).all()
