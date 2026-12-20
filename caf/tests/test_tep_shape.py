"""The plant's spike and clipping check, and faults on analysers that hold their value (caf/fields/plant.py, caf/data/faults.py)."""
import numpy as np
import pytest

from caf.data import faults
from caf.fields import plant

H, T = 20, 24
N = H * T


def stream(g, per, phase, runs=30):
    """Noisy readings every `per` samples, held in between."""
    u = g.standard_normal((runs, N // per + 2))
    t = np.arange(N)
    return np.take_along_axis(u, np.broadcast_to((t - phase) // per + 1, (runs, N)), 1)


@pytest.mark.parametrize("per,phase", [(1, 0), (2, 1), (5, 3)])
def test_shape_sees_spikes_and_clipping_and_ignores_a_slow_change(per, phase):
    g = np.random.default_rng(0)
    x = stream(g, per, phase)
    assert plant.periods(x[:, :, None]).tolist() == [[per, phase if per > 1 else 0]]
    p = np.array([per])
    f = lambda v: plant.shape(v[:, :, None], H, plant.step_sd(x[:, :, None], p), p)          # noqa: E731
    b = np.median(f(x), (0, 1))
    up = np.maximum((np.arange(N) - phase) // per, 0) * per
    world = x + np.minimum(up / 200, 1.0) * 8                               # a real change: slow, large, seen at the sensor's own updates
    y = {k: np.stack([faults.held(r, per, phase, k, g, "large", 0, N, H, 8 * H, 4 * H)[0] for r in x]) for k in ("spike", "clip")}
    d = {k: (f(v) - b).mean((0, 1, 2)) for k, v in dict(world=world, **y).items()}
    assert abs(d["world"][0]) < 0.15 and abs(d["world"][1]) < 0.02
    assert d["spike"][0] > 0.5
    # an analyser gives 10 or 4 readings per hour, so two clipped ones in the same hour are rare: visible, but weak by nature
    assert d["clip"][1] > (0.03 if per == 1 else 0.005) and d["clip"][1] > d["world"][1] + 0.004


@pytest.mark.parametrize("name", faults.GENERAL)
def test_a_fault_never_breaks_the_hold(name):
    """The fingerprint found in E0: a broken analyser must still change only at its own update times, and stay untouched before the fault."""
    g = np.random.default_rng(3)
    for per, phase in ((2, 0), (2, 1), (5, 4)):
        for r in stream(g, per, phase, 20):
            a = 8 * H
            y, f = faults.held(r, per, phase, name, g, "large", a, N, H, 8 * H, 4 * H)
            t = np.flatnonzero(np.diff(y)) + 1
            assert (t % per == phase).all() and (y[:a] == r[:a]).all() and not (y == r).all()


def test_sensors_without_a_hold_get_the_plain_fault():
    r = stream(np.random.default_rng(4), 1, 0, 1)[0]
    a, f = faults.held(r, 1, 0, "noise", np.random.default_rng(5), "large", 100, N, H, 8 * H, 4 * H)
    b = faults.apply(r, faults.draw("noise", np.random.default_rng(5), "large", 100, N, N, win=H, ramp=8 * H, min_lag=4 * H))
    assert (a == b).all()
