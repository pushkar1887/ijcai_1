"""X6-v1 PTT syndrome: a per-beat e-value under the contaminated-Gaussian null; it sees a replayed (phase-shifted) pulse."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x06_cinc as x6  # noqa: E402


def _beats(rng, T=300.0, hr=75.0, ptt=0.35, sd=0.01, outlier=0.0):
    ecg = np.cumsum(rng.normal(60.0 / hr, 0.02, int(T * hr / 60) + 10))
    ecg = ecg[ecg < T]
    d = ptt + rng.normal(0, sd, len(ecg))
    bad = rng.random(len(ecg)) < outlier
    d[bad] = rng.uniform(0.05, 0.6, bad.sum())
    return ecg, np.sort(ecg + d)


def test_ptt_clean_is_valid():
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(40):
        e, p = _beats(rng, outlier=0.03)
        le = x6.ptt_loge(e, p, 0.05, 0.6, x6.CAL, v=0.01 ** 2)
        vals.append(le)
    le = np.concatenate(vals)
    assert le.mean() < 0.0                               # clean: negative drift
    assert np.exp(le).mean() < 1.5                       # per-step products of e-values; heavy right tail allowed


def test_ptt_sees_replayed_pulse():
    """X6's mimic: the pulse's own 0-20 s replayed at 70-90 s. Same rate, but the old heart-rate variability, so its
    phase against the current ECG drifts. (A CONSTANT phase shift is a new stable transit time; the registered
    re-lock rule absorbs it after 5 beats: a known blind spot.)"""
    rng = np.random.default_rng(1)
    e, p = _beats(rng)
    replay = p[p < 20.0] + 70.0
    p2 = np.sort(np.r_[p[(p < 70) | (p >= 90)], replay])
    le = x6.ptt_loge(e, p2, 0.05, 0.6, x6.CAL, v=0.01 ** 2)
    ends = np.arange(x6.CAL[0] + x6.WIN, x6.CAL[1] + 1e-9, x6.STEP)
    fault = (ends > 72) & (ends <= 90)
    assert le[fault].mean() > 1.0 and le[~fault & (ends < 68)].mean() < 0.0
