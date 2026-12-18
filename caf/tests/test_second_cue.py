"""Deciding check: the IMU physics checks respond to the faults they should, and stay blind where physics is obeyed."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import second_cue as sc  # noqa: E402
from caf.data.inject import rotation_matrix  # noqa: E402


def swing(n=40, seed=0):
    """An IMU turning about a fixed axis: gravity in the sensor frame turns as dg/dt = -w x g. (n, 6, WIN)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 6, sc.WIN))
    t = np.arange(sc.WIN) / sc.FS
    for i in range(n):
        ax = rng.standard_normal(3)
        ax /= np.linalg.norm(ax)
        f, p = rng.uniform(0.3, 0.8), rng.uniform(0, 6)
        ang, w = 0.8 * np.sin(2 * np.pi * f * t + p), 0.8 * 2 * np.pi * f * np.cos(2 * np.pi * f * t + p)
        g0 = rotation_matrix(rng.standard_normal(3), rng.uniform(0, 180)) @ np.array([0, 0, sc.G0])
        out[i, :3] = np.stack([rotation_matrix(ax, -np.rad2deg(a)) @ g0 for a in ang], 1)
        out[i, 3:] = ax[:, None] * w
    return out + rng.normal(0, 0.02, out.shape)


def test_gyro_check_has_the_right_sign_and_ignores_rotation():
    W = swing()
    good = sc.physics(W)[:, 1]
    bad = W.copy()
    bad[:, 3:] *= -1
    assert np.median(good) < 0.2 and np.median(sc.physics(bad)[:, 1]) > 0.8
    R = rotation_matrix([1, 2, 3], 70)
    rot = np.concatenate([np.einsum("ij,njt->nit", R, W[:, :3]), np.einsum("ij,njt->nit", R, W[:, 3:])], 1)
    assert np.allclose(sc.physics(rot)[:, :2], sc.physics(W)[:, :2])           # a turned IMU obeys the same physics


def test_each_check_sees_its_fault():
    W = swing()
    base = sc.physics(W)
    gain, stuck, sat, spike = W * 1.6, W.copy(), W.copy(), W.copy()
    stuck[:] = W[:, :, :1]
    sat = np.clip(W, np.quantile(W, 0.2, -1, keepdims=True), np.quantile(W, 0.8, -1, keepdims=True))
    spike[:, 0, 100] += 30
    for x, k in ((gain, 0), (stuck, 2), (sat, 3), (spike, 4)):
        assert np.median(sc.physics(x)[:, k]) > np.quantile(base[:, k], 0.99)


def test_scale_is_one_at_the_clean_99_point_and_knn_skips_own_subject():
    rng = np.random.default_rng(0)
    pat, phy, own = rng.normal(size=(2000, 4)), rng.normal(size=(2000, 5)), np.repeat(np.arange(8), 250)
    S = sc.Scale(pat, phy, own)
    c1 = sc.knn(pat / S.sd, S.L, own, own) / S.q1
    assert abs((c1 > 1).mean() - 0.01) < 0.002
    assert S(np.full(4, 9.0), phy[0])[0] > 1 and S(pat[0], np.full(5, 9.0))[1] > 1
    two = np.array([[0.0], [0.0], [5.0]] * 5)
    assert np.allclose(sc.knn(two[:1], two, np.zeros(15), np.ones(1)), 0)


def test_win_rate_and_bootstrap():
    rows = []
    for c in range(6):
        b = dict(set="A", case=str(c), subject=c)
        rows += [dict(b, kind="real", C0=1.0), dict(b, kind="clean", C0=0.0, kept=True)]
        rows += [dict(b, kind="x", kept=True, C0=2.0), dict(b, kind="x", kept=True, C0=0.5), dict(b, kind="y", kept=False)]
    cases, cl, W = sc.win_table(rows, ("x", "y"), "C0")
    assert W.shape == (6, 2) and np.allclose(W[:, 0], 0.5) and np.isnan(W[:, 1]).all() and sc.macro(W) == 0.5
    assert np.allclose(sc.boot(cl, [W], B=20), 0.5)
