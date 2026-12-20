"""The wearable features must mean the same at the sampling rates of the fresh datasets (25, 50, 56.35 Hz) as at PAMAP2's 100 Hz."""
import numpy as np
import pytest

from caf.fields import imu


def person(fs, seconds=600, M=3, seed=0):
    """A made-up body: IMUs that rotate with bounded speed; acceleration = turned gravity + movement + sensor noise."""
    g = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    out = []
    for m in range(M):
        a, b = 0.6 * np.sin(2 * np.pi * 0.5 * t + m), 0.4 * np.sin(2 * np.pi * 0.3 * t + 2 * m)
        da, db = np.gradient(a, t), np.gradient(b, t)
        G = imu.G0 * np.stack([-np.sin(b), np.sin(a) * np.cos(b), np.cos(a) * np.cos(b)], 1)
        w = np.stack([da, np.cos(a) * db, -np.sin(a) * db], 1)               # body rates for roll a, pitch b, yaw 0
        out.append(np.concatenate([G, w], 1) + g.standard_normal((len(t), 6)) * 0.05)
    return np.stack(out, 1).astype(np.float32)


def middle(fs):
    I = imu.Imu({p: person(fs, seed=p) for p in range(3)}, fs)
    assert I.L == round(2.56 * fs) and I.runs(0) == int(600 * fs) // I.L // imu.BLOCK
    return dict(zip(imu.CHECKS, np.median(np.concatenate([I.F[p][0][1] for p in range(3)]), 0)))


@pytest.mark.parametrize("fs", [25.0, 50.0, 56.35])
def test_checks_mean_the_same_at_every_rate(fs):
    """Same body, other sampling rate: the physical checks agree with 100 Hz. (Roughness and noise floor depend on the rate by nature;
    they are only ever compared with people recorded by the same device.)"""
    a, b = middle(fs), middle(100.0)
    for k, tol in (("gravity", 0.1), ("turn", 0.15), ("range", 1e-9), ("flat_top", 0.03)):
        assert abs(a[k] - b[k]) < tol, (k, a[k], b[k])


@pytest.mark.parametrize("fs", [25.0, 56.35])
def test_gyro_amplified_ten_times_and_clipped_is_visible(fs):
    """The real HuGaDB fault as its authors describe it."""
    x = person(fs)
    y = x.copy()
    y[:, 0, 3:] = np.clip(10 * y[:, 0, 3:], -np.deg2rad(200), np.deg2rad(200))
    I, J = imu.Imu({0: x}, fs), imu.Imu({0: y}, fs)
    a, b = np.median(I.F[0][0][1], 0), np.median(J.F[0][0][1], 0)
    assert b[imu.CHECKS.index("turn")] > a[imu.CHECKS.index("turn")] + 0.3


def test_range_check_uses_each_units_own_limit():
    x = person(25.0)
    x[:, 1, 0] = np.clip(x[:, 1, 0] * 20, -5 * imu.G0, 5 * imu.G0)           # a wrist unit that saturates at 5 g
    k = imu.CHECKS.index("range")
    own = imu.Imu({0: x}, 25.0, [(g * imu.G0, np.deg2rad(1200)) for g in (18, 5, 18)])
    one = imu.Imu({0: x}, 25.0, (18 * imu.G0, np.deg2rad(1200)))
    assert np.median(own.F[0][1][1][:, k]) > 0.5 and np.median(one.F[0][1][1][:, k]) == 0 and np.median(own.F[0][0][1][:, k]) == 0
