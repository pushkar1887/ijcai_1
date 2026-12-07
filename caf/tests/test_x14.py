"""X14: the restricted unpickler loads numpy data and refuses anything else; spectral reading; robust Kalman modes;
exercise-onset mask."""
import io
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x14_dalia as x14  # noqa: E402


def test_safe_unpickler_loads_numpy_dicts():
    d = {"signal": {"wrist": {"BVP": np.arange(6.0).reshape(-1, 1)}}, "label": np.array([60.0, 61.0])}
    out = x14.SafeUnpickler(io.BytesIO(pickle.dumps(d, protocol=2)), encoding="latin1").load()
    assert np.array_equal(out["label"], d["label"]) and out["signal"]["wrist"]["BVP"].shape == (6, 1)


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_safe_unpickler_blocks_code_execution():
    with pytest.raises(pickle.UnpicklingError, match="blocked global"):
        x14.SafeUnpickler(io.BytesIO(pickle.dumps(_Evil(), protocol=2))).load()


def test_peak_reading_of_a_sine():
    t = np.arange(0, 8, 1 / x14.FS_BVP)
    z, sharp = x14.peak_bpm(np.sin(2 * math.pi * 1.5 * t), x14.FS_BVP)
    _, noise = x14.peak_bpm(np.random.default_rng(0).normal(size=len(t)), x14.FS_BVP)
    assert abs(z - 90.0) < 1.5 and sharp > 3 * noise


def test_robust_modes_resist_an_outlier():
    z = np.full(60, 80.0)
    z[30] = 180.0
    kf = x14.kalman(z, Q=1.0, R=4.0, mode="kf")
    wolf = x14.kalman(z, Q=1.0, R=4.0, mode="wolf")
    e6 = x14.kalman(z, Q=1.0, R=4.0, mode="e6", prior=np.full(60, 0.8))
    qlow = np.full(60, 0.9)
    qlow[30] = 0.01
    qo = x14.kalman(z, Q=1.0, R=4.0, mode="qonly", pi=qlow)
    jump = {k: abs(v[30] - 80.0) for k, v in dict(kf=kf, wolf=wolf, e6=e6, qo=qo).items()}
    assert jump["kf"] > 30 and jump["wolf"] < jump["kf"] and jump["e6"] < 2 and jump["qo"] < 2


def test_onset_mask():
    act = np.array([1, 1, 4, 4, 4, 4, 1, 7, 7])
    t = np.array([0, 2, 4, 30, 63, 70, 72, 74, 200], float)
    m = x14.onset_mask(act, t)
    assert list(m) == [False, False, True, True, True, False, False, True, False]
