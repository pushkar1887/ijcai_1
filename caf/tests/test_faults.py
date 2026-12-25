"""Every fault of the published menu does what its formula says."""
import numpy as np
import pytest

from caf.data import faults as F

G = np.random.default_rng


def one(name, size="large", a=400, b=900, n=1200, **k):
    return F.draw(name, G(1), size, a, b, n, **k)


def test_formulas():
    x = G(0).normal(5, 2, 1200)
    f = one("bias")
    assert 4 <= abs(f["d"]) <= 10 and np.allclose(F.apply(x, f, 5, 2)[400:900], x[400:900] + 2 * f["d"])
    f = one("drift", ramp=250)
    y = F.apply(x, f, 5, 2) - x
    assert np.allclose(y[650:900], 2 * f["d"]) and np.isclose(y[400], 2 * f["d"] / 250)
    f = one("gain")
    assert np.allclose(F.apply(x, f, 5, 2)[400:900], 5 + f["k"] * (x[400:900] - 5))
    f = one("noise")
    assert abs((F.apply(x, f, 5, 2) - x)[400:900].std() / (2 * f["k"]) - 1) < .1
    assert (F.apply(x, one("stuck"))[400:900] == x[399]).all()
    d = F.apply(x, one("spike", win=100), 5, 2) - x
    assert (d != 0).sum() == 5 and np.allclose(np.abs(d[d != 0]), 2 * abs(one("spike")["h"]))
    f = one("clip")
    y = F.apply(x, f, 5, 2)[400:900]
    assert y.max() <= 5 + 2 * f["k"] + 1e-9 and y.min() >= 5 - 2 * f["k"] - 1e-9
    assert np.abs(F.apply(x, one("loss"), 5, 2)[400:900]).max() < .2
    f = one("replay", a=900, b=1000, min_lag=200)
    assert f["lag"] >= 200 and np.array_equal(F.apply(x, f)[900:1000], x[900 - f["lag"]:1000 - f["lag"]])
    assert F.draw("replay", G(0), "large", 100, 900, 1200, min_lag=200) is None


def test_outside_the_fault_nothing_changes():
    x = G(0).normal(size=(1200, 6))
    for n in F.IMU:
        f = one(n, a=700, b=900, win=100, min_lag=300)
        y = F.apply(x, f)
        assert np.array_equal(np.delete(y, range(700, 900), 0), np.delete(x, range(700, 900), 0)) and not np.array_equal(x, y), n
        assert np.array_equal(y, F.apply(x, f)), n                          # deterministic


def test_rotation_keeps_length():
    x = G(0).normal(size=(1200, 6))
    f = one("misplaced")
    y = F.apply(x, f)
    assert 30 <= f["deg"] <= 60
    for c in (slice(0, 3), slice(3, 6)):
        assert np.allclose(np.linalg.norm(y[:, c], axis=1), np.linalg.norm(x[:, c], axis=1))


def test_ecg_noise_has_the_chosen_level():
    x = np.sin(np.arange(20000) / 9.)
    bank = {k: G(2).normal(size=50000) for k in F.ECG}
    for n in F.ECG:
        f = F.draw(n, G(3), "large", 12000, 16000, 20000)
        e = (F.apply(x, f, bank=bank) - x)[12000:16000]
        assert abs(10 * np.log10(x[:12000].var() / e.var()) - f["snr"]) < .3


@pytest.mark.parametrize("n", F.ABP)
def test_abp(n):
    t = np.arange(250 * 60) / 250
    x = 80 + 40 * np.maximum(np.sin(2 * np.pi * 1.2 * t), 0) ** 2
    for seed in range(5):
        f = F.draw(n, G(seed), "large", 250 * 30, 250 * 54, len(x), fs=250)
        y = F.apply(x, f)[250 * 30:250 * 54]
        assert np.isfinite(y).all() and y.max() <= 301 and y.min() > -60
        if n == "abp_max":
            assert y[-1] > 170 and np.ptp(y[-500:]) < 10
        if n == "abp_damped":
            assert np.ptp(y[-500:]) < .5 * np.ptp(y[:500])
        if n == "abp_square":
            assert set(np.round(np.unique(y))) <= {0.0, 200.0}


def test_ppg_spectrum_and_size():
    """Inside single artifacts (the first 4 s are always one artifact): mean slope and mean size as published."""
    fs, n4 = 250, 1000
    f, w = np.fft.rfftfreq(n4, 1 / fs), np.hanning(n4)
    k = (f > 1) & (f < 20)
    for n, (_, mu, sd, shape, rate) in F.PPG_PAR.items():
        Z = np.array([F.ppg(n4, n, G(i), fs) for i in range(400)])
        sl = [np.polyfit(np.log10(f[k]), 10 * np.log10(np.abs(np.fft.rfft(z * w))[k] ** 2 + 1e-30), 1)[0] for z in Z]
        assert abs(np.mean(sl) - mu) < 1.5 and abs(np.std(sl) - sd) < 2.5, (n, np.mean(sl), np.std(sl))
        assert abs(Z.std(1).mean() / (shape / rate) - 1) < .2, n


def test_stress_replays_round4():
    """Round 4 stress forms (plan 5.13): the plain replay draws as before; the noisy one adds noise at the level of the stretch before the
    fault; the gain one stays within 5% of the replay about the healthy mean."""
    g = np.random.default_rng(3)
    x = np.cumsum(g.standard_normal((4000, 3)), 0) + g.standard_normal((4000, 3)) * 0.2
    a, b = 3000, 3200
    p0, p1 = (F.draw(n, np.random.default_rng(9), "large", a, b, len(x), min_lag=200) for n in ("replay", "replay_noise"))
    assert p0["lag"] == p1["lag"]                                            # the same lag from the same generator
    y0, y1 = F.apply(x, p0), F.apply(x, p1)
    w = x[a - 10 * (b - a):a]
    sn = np.std(np.diff(w, 2, axis=0), axis=0) / np.sqrt(6)
    assert np.allclose(np.std(y1[a:b] - y0[a:b], axis=0), sn, rtol=0.2)
    pg = F.draw("replay_gain", np.random.default_rng(9), "large", a, b, len(x), min_lag=200)
    assert pg["lag"] == p0["lag"] and 0.95 <= pg["k"] <= 1.05
    yg = F.apply(x, pg, mu=1.5)
    assert np.allclose(yg[a:b] - 1.5, pg["k"] * (y0[a:b] - 1.5))
    assert "replay_noise" not in F.GENERAL and "replay_gain" not in F.IMU
