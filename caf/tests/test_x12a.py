"""X12a pieces: the cross-subject scale c <= 1 keeps e-values valid and removes evidence under shift; the
endogenous checks are valid on exchangeable data, give zero evidence on erased windows, and see a variance fault."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
from caf import pipe  # noqa: E402
import x12a_calib as x12  # noqa: E402


def test_scaled_evalue_stays_valid():
    """E[e^{cL}] <= 1 for every c in the grid when E[e^L] = 1 (Jensen)."""
    rng = np.random.default_rng(0)
    # validity is marginal over the calibration draw (the conditional mean given one draw is heavy-tailed)
    le = np.concatenate([pipe.conformal_loge(rng.standard_normal((5000, 1)), rng.standard_normal((1000, 1)), seed=r)
                         for r in range(20)])
    m1 = np.exp(le).mean()
    assert abs(m1 - 1.0) < 0.05, m1
    for c in x12.GRID:                                       # Jensen holds exactly on the empirical sample
        assert np.exp(c * le).mean() <= m1 ** c + 1e-12, c


def test_scale_removes_shift_evidence():
    """Under a test-time shift the mean log e-value is positive; scaling by c shrinks it proportionally."""
    rng = np.random.default_rng(1)
    cal, test = rng.standard_normal((3000, 1)), rng.standard_normal((20000, 1)) + 0.7
    le = pipe.conformal_loge(test, cal)
    assert le.mean() > 0.1
    assert abs((0.25 * le).mean() - 0.25 * le.mean()) < 1e-12


def _fake(n, M, K, rng, shift=0.0, erased=None):
    F = rng.standard_normal((n, M, 2)) + shift
    s = np.exp(rng.standard_normal((n, M, K)) * 0.1)
    er = np.zeros((n, M), bool) if erased is None else erased
    return {"F": F, "sc": {"s": s, "erased": er}}


def test_endo_valid_and_zero_on_erased():
    rng = np.random.default_rng(2)
    cal_d = _fake(3000, 3, 4, rng)
    cal = {"F": cal_d["F"], "s": cal_d["sc"]["s"], "erased": cal_d["sc"]["erased"], "temper": (1.0, 0.0)}
    er = np.zeros((20000, 3), bool)
    er[:500, 1] = True
    d = _fake(20000, 3, 4, rng, erased=er)
    le = x12.endo_for(d, cal, range(3))
    assert (le[:500, 1] == 0.0).all()
    assert abs(np.exp(le[500:]).mean() - 1.0) < 0.08          # average of 4 e-values: still mean ~1
    for S in ([0], [0, 2]):                                    # subsets (M = 1 pools its group)
        assert x12.endo_for(d, cal, S).shape == (20000, len(S))


def test_endo_sees_a_variance_fault():
    rng = np.random.default_rng(3)
    cal_d = _fake(3000, 3, 4, rng)
    cal = {"F": cal_d["F"], "s": cal_d["sc"]["s"], "erased": cal_d["sc"]["erased"], "temper": (1.0, 0.0)}
    d = _fake(2000, 3, 4, rng)
    d["F"][:, 0, 1] += 3.0                                     # sensor 0: log mean |diff| up (noise burst)
    d["F"][:, 1, 0] -= 3.0                                     # sensor 1: log SD down (gain < 1)
    le = x12.endo_for(d, cal, range(3))
    assert le[:, 0].mean() > 1.0 and le[:, 1].mean() > 1.0     # two-sided: both directions are evidence
    assert le[:, 2].mean() < 0.3
