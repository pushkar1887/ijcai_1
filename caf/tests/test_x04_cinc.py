"""X4 CinC half: the injected families do what the registered design says, and only inside 70-90 s."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x04_cinc as x4c  # noqa: E402
import x06_cinc as x6  # noqa: E402

FS = x6.FS
A, B = int(70 * FS), int(90 * FS)


def _pulse(T=300.0):
    t = np.arange(int(T * FS)) / FS
    return 80.0 + 20.0 * np.sin(2 * np.pi * 1.2 * t) + np.random.default_rng(0).normal(0, 0.5, len(t))


def test_faults_only_inside_interval():
    x = _pulse()
    for fam in ("mimic", "stuck", "spikes", "lead-off", "saturation", "gain", "em"):
        y = x4c.fault_one(x, fam, np.random.default_rng(1), x6.SOS_P, np.random.default_rng(2).normal(size=10 ** 5))
        assert np.array_equal(y[:A], x[:A]) and np.array_equal(y[B:], x[B:]), fam
        assert not np.allclose(y[A:B], x[A:B]), fam


def test_family_shapes():
    x = _pulse()
    rng = np.random.default_rng(1)
    ref, med = x4c._raw_ref(x)
    assert np.all(x4c.fault_one(x, "stuck", rng, x6.SOS_P)[A:B] == x[A])
    s = x4c.fault_one(x, "saturation", rng, x6.SOS_P)[A:B]
    assert s.max() <= med + 0.3 * ref + 1e-9 and s.min() >= med - 0.3 * ref - 1e-9
    g = x4c.fault_one(x, "gain", rng, x6.SOS_P)[A:B]
    assert np.allclose(g - med, 3.0 * (x[A:B] - med))
    assert np.array_equal(x4c.fault_one(x, "mimic", rng, x6.SOS_P)[A:B], x[: B - A])


def test_lead_off_sits_above_the_flatline_flag():
    """Filtered lead-off segment: SD about 5% of the filtered amplitude reference (flat flag fires below 2%)."""
    x = _pulse()
    y = x4c.fault_one(x, "lead-off", np.random.default_rng(3), x6.SOS_P)
    yf, _ = x6._filt(y, x6.SOS_P)
    ref = x6._ref(x6._filt(x, x6.SOS_P)[0], x6.DEC[0])
    sd = yf[A + 2 * FS: B - 2 * FS].std() / ref
    assert 0.03 < sd < 0.08, sd
