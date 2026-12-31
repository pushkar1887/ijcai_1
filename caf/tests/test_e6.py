"""E6 (plan 10) on made-up data only: the size grid of faults.draw keeps the random stream, "named completely" on toy scores, the jobs."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

from caf.data import faults  # noqa: E402
import e6  # noqa: E402


@pytest.mark.parametrize("kind,at,key", [("bias", 3, "d"), ("drift", 8, "d"), ("noise", 1.5, "k")])
def test_draw_at_sets_the_size_and_keeps_the_stream(kind, at, key):
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    f0 = faults.draw(kind, a, "large", 100, 400, 1000, 25.0, win=64, ramp=300, min_lag=300)
    f1 = faults.draw(kind, b, "large", 100, 400, 1000, 25.0, win=64, ramp=300, min_lag=300, at=at)
    assert a.integers(2 ** 31) == b.integers(2 ** 31)                       # the same draws were taken from the stream
    assert {x: y for x, y in f0.items() if x != key} == {x: y for x, y in f1.items() if x != key}
    assert f1[key] == (np.sign(f0[key]) * at if key == "d" else at)


def test_draw_at_only_for_the_grid_kinds():
    with pytest.raises(ValueError):
        faults.draw("gain", np.random.default_rng(0), "large", 100, 400, 1000, at=2)


def test_held_passes_the_size_on():
    x = np.zeros(200)
    y, f = faults.held(x, 1, 0, "bias", np.random.default_rng(1), "large", 50, 200, 20, 160, 80, at=2)
    assert abs(f["d"]) == 2 and np.allclose(np.abs(y[50:]), 2) and not y[:50].any()


def test_complete():
    """Two broken sensors (0 and 1) of three; the second starts at window 4; horizon 3 after it."""
    T, cut = 10, 1.0
    S = np.zeros((5, T, 3))
    S[0, 5, :2] = 2                                                         # both together after the second start: complete
    S[1, 2, 2] = 2                                                          # a healthy sensor first
    S[1, 5, :2] = 2
    S[2, 3, 0] = 2                                                          # only the first, never both together
    S[3, 2, :2] = 2                                                         # both together, but before the second start
    S[4, 8, :2] = 2                                                         # both together after the horizon: too late
    broken = np.zeros((5, 3), bool)
    broken[:, :2] = True
    s1, s2 = np.full(5, 1), np.full(5, 4)
    assert e6.complete(S, cut, broken, s1, s2, 3).tolist() == [2, 3, 1, 1, 0]


def test_jobs_and_grid():
    assert len(e6.jobs("dsads")) == 8 and len(e6.jobs("realdisp")) == 17 and len(e6.jobs("plant")) == 25
    assert e6.GRID == {"bias": (1, 2, 3, 4, 5, 6, 8, 10), "drift": (1, 2, 3, 4, 5, 6, 8, 10), "noise": (0.5, 1, 1.5, 2, 3)}
    assert "stuck" not in e6.PAIR_MENU and set(e6.PAIR_MENU) | {"stuck"} == set(faults.IMU) and e6.LATER == 8
