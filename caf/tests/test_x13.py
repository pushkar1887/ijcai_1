"""X13: inter-sensor lag touches one IMU only; critic width argument; the default critic is unchanged."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))


def test_lag_shifts_one_imu():
    import x13_sensitivity as x13
    X = np.arange(20 * 3 * 2, dtype=float).reshape(20, 3, 2)
    Y = x13.lag(X, 1, 3)
    assert (Y[3:, 1] == X[:-3, 1]).all() and (Y[:3, 1] == X[0, 1]).all() and (Y[:, [0, 2]] == X[:, [0, 2]]).all()
    assert x13.lag(X, 1, 0) is X


def test_critic_widths_default_and_narrow():
    from caf.models.nets import Critic
    assert Critic([6] * 3).encs[0].dim == 128 and Critic([6] * 3).encs[0].proj.in_features == 128 * 16
    c = Critic([6] * 3, widths=(8, 16, 16, 32))
    assert c.encs[0].dim == 32 and tuple(c.W.shape) == (3, 32, 32)


def test_label_flip_always_moves_to_another_class():
    K = 12
    rng = np.random.default_rng(0)
    y = rng.integers(0, K, 5000)
    z = (y + rng.integers(1, K, len(y))) % K               # the rule in runner.fit_fold
    assert (z != y).all() and len(np.unique(z)) == K
