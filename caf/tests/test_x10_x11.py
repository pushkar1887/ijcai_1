"""X10 / X11 helpers: lag-mimic shift, CUSUM delays obey the slope law on constant evidence, partner minimum,
CinC beat shift, per-family accuracy."""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x10_law as x10  # noqa: E402


def test_shift_moves_only_channel_m_on_both_layouts():
    W = np.arange(10 * 3, dtype=float).reshape(10, 3)
    s = x10.shift(W, 1, 2)
    assert s.shape == (8, 3) and (s[:, 1] == W[2:, 1]).all() and (s[:, [0, 2]] == W[:8, [0, 2]]).all()
    W4 = np.arange(2 * 10 * 3 * 2, dtype=float).reshape(2, 10, 3, 2)
    s4 = x10.shift(W4, 2, 3, axis=1)
    assert s4.shape == (2, 7, 3, 2) and (s4[:, :, 2] == W4[:, 3:, 2]).all() and (s4[:, :, :2] == W4[:, :7, :2]).all()


def test_constant_evidence_gives_slope_times_L_near_one():
    for Lr in (0.25, 0.5, 1.0):
        d = x10.delays(np.full(200, Lr))
        slope = np.polyfit(x10.HS, d, 1)[0]
        assert 0.85 <= slope * Lr <= 1.15, (Lr, d)


def test_syn_min_and_cut():
    c = np.full((2, 3, 3), np.nan)
    c[0, 0, 1], c[0, 0, 2] = 2.0, 1.0
    s = x10.syn_min(c)
    assert s[0, 0] == 1.0 and np.isnan(s[0, 1]) and np.isnan(s[1]).all()
    eps = x10.cut(np.full(1000, 0.5), np.random.default_rng(0))
    assert len(eps) == 8 and all(len(e) == len(x10.HS) for e in eps)
    assert x10.cut(np.zeros(50), np.random.default_rng(0)) == []


def test_cinc_beat_shift_and_partner_min():
    import x1011_cinc as xc
    b = [np.arange(0.0, 10.0, 0.8), np.arange(0.3, 10.0, 0.8), None]
    s = xc.shifted(b, 1)
    assert np.allclose(s[1], (b[1] - 3.0)[b[1] - 3.0 >= 0]) and np.array_equal(s[0], b[0]) and s[2] is None
    assert xc.delays(np.full(60, 1.0)) == x10.delays(np.full(60, 1.0))


def test_family_acc_counts_windows_inside_each_fault():
    import x11_ablate as x11
    from caf.data.inject import Fault
    T, starts = 3000, np.arange(0, 3000 - 256 + 1, 128)
    lab = np.zeros(len(starts), int)
    belief = np.zeros((len(starts), 12))
    belief[:, 0] = 1.0
    out = x11.family_acc(lab, belief, [Fault("stuck", 0, 1000, 1600)], starts, T)
    c, n = out["stuck"]
    assert n > 0 and c == n
