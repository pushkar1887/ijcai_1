"""X14-R1 decoders: the t density is a density, a = 0 is the plain process model, and the soft t gate keeps lock
where the Gaussian gate loses it (a step change in HR)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x14_dalia as x14  # noqa: E402
import x14_r1 as r1  # noqa: E402


def test_t_density_integrates_to_one():
    xs = np.linspace(-400, 400, 400001)
    assert abs(np.trapezoid([r1.tpdf(x, 10.0) for x in xs], xs) - 1.0) < 2e-3


def test_reproduces_x14_decoders_and_a_zero():
    rng = np.random.default_rng(0)
    z = 80 + np.cumsum(rng.normal(0, 1, 500)) + rng.normal(0, 2, 500)
    pi = rng.uniform(0.2, 0.9, 500)
    for mode, old in (("kf", "kf"), ("wolf", "wolf"), ("e6", "e6")):
        new = r1.kf(z, 2.0, 5.0, mode, pi=pi)
        ref = x14.kalman(z, 2.0, 5.0, old, prior=pi)
        assert np.allclose(new, ref, atol=1e-9), mode
    u = rng.uniform(0, 1, 500)
    assert np.allclose(r1.kf(z, 2.0, 5.0, "e6t", pi=pi, u=u, a=0.0), r1.kf(z, 2.0, 5.0, "e6t", pi=pi))


def test_t_gate_keeps_lock_on_a_step():
    hr = np.r_[np.full(100, 80.0), np.full(200, 130.0)]
    z = hr + np.random.default_rng(1).normal(0, 2, 300)
    pi = np.full(300, 0.6)
    g = r1.kf(z, 2.2, 5.5, "e6", pi=pi)
    t = r1.kf(z, 2.2, 5.5, "e6t", pi=pi)
    assert abs(t[-1] - 130) < 5 and abs(g[-1] - 130) > abs(t[-1] - 130)
