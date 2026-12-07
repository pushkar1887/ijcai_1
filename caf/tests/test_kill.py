"""Stage K (plan §U): CUSUM with reset, episode scoring, matched threshold, sign-flip test, conformal helpers
and the same-encoder regression baseline."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import kill_test as kt  # noqa: E402
from caf.models import train as tr  # noqa: E402


def test_cusum_events_reset():
    le = np.ones((7, 2))
    le[:, 1] = -1.0
    ev = kt.cusum_events(le, hgrid=np.array([2.5]))
    assert ev.shape == (7, 1, 2)
    assert np.flatnonzero(ev[:, 0, 0]).tolist() == [2, 5]          # G = 1, 2, 3 -> alarm, reset, 1, 2, 3 -> alarm
    assert not ev[:, 0, 1].any()
    assert kt.cusum_events(np.full((3, 1), np.nan), hgrid=np.array([0.1])).sum() == 0   # NaN = no evidence


def test_episode_stats():
    ev = np.zeros((10, 1, 3), bool)
    ev[4, 0, 1] = True                                  # first alarm in [3, 8) on the wrong sensor
    ev[6, 0, 0] = True
    d, i = kt.episode_stats(ev, 3, 8, 0)
    assert d.tolist() == [True] and i.tolist() == [False]
    ev[:] = False
    ev[5, 0, [0, 2]] = True                             # two sensors at once: detected, not isolated
    d, i = kt.episode_stats(ev, 3, 8, 0)
    assert d.tolist() == [True] and i.tolist() == [False]
    ev[:] = False
    ev[2, 0, 1] = True                                  # before the episode: ignored
    ev[7, 0, 0] = True
    d, i = kt.episode_stats(ev, 3, 8, 0)
    assert d.tolist() == [True] and i.tolist() == [True]
    ev2 = np.stack([ev, np.zeros_like(ev)])             # leading method axis
    d, i = kt.episode_stats(ev2, 3, 8, 0)
    assert d.tolist() == [[True], [False]] and i.tolist() == [[True], [False]]


def test_matched_h_and_signflip():
    fb = np.array([5.0, 3.0, 2.0, 2.9, 1.0, 0.5])
    assert kt.matched_h(fb, 2.81) == (4, True)          # index 3 breaks the run of fb <= 2.81
    assert kt.matched_h(np.array([9.0, 8.0]), 1.0) == (1, False)
    assert abs(kt.signflip(np.ones(8)) - 1 / 256) < 1e-12
    assert kt.signflip(np.r_[np.ones(4), -np.ones(4)]) > 0.5
    p = kt.signflip(np.ones(40), n_mc=2000)
    assert p < 0.01


def test_cle_nan_is_zero_and_pairmin():
    cal = np.random.default_rng(0).normal(size=(200, 2))
    s = np.array([[0.0, np.nan], [10.0, 0.0]])
    le = kt.cle(s, cal)
    assert le[0, 1] == 0.0 and le[1, 0] > le[0, 0]
    pair = np.full((2, 3, 3), np.nan)
    pair[:, 0, 1], pair[:, 0, 2] = 10.0, 0.0
    calp = np.random.default_rng(1).normal(size=(200, 3, 3))
    pm = kt.cle_pairmin(pair, calp)
    assert pm.shape == (2, 3) and pm[0, 1] == 0.0 and pm[0, 2] == 0.0
    assert pm[0, 0] < kt.cle(np.full((1, 1), 10.0), calp[:, 0, 1][:, None])[0, 0]   # min over partners


def test_regressor_learns_copy_and_ignores_target():
    rng = np.random.default_rng(0)
    n, M, C, L = 256, 3, 2, 32
    base = rng.normal(size=(n, 1, C, L)).astype(np.float32)
    W = np.concatenate([base, base + 0.1 * rng.normal(size=base.shape).astype(np.float32),
                        rng.normal(size=base.shape).astype(np.float32)], 1)
    for hetero in (False, True):
        mod = tr.train_regressor(W, np.ones((n, M), bool), seed=0, epochs=15, hetero=hetero)
        av = np.ones((n, M), bool)
        s2 = tr.reg_resid_var(mod, W, av)
        sc = tr.reg_scores(mod, W, av, s2=s2)
        Ws = W.copy()
        Ws[:, 1] = W[rng.permutation(n), 1]             # sensor 1 replaced by another window's copy
        sc_s = tr.reg_scores(mod, Ws, av, s2=s2)
        assert np.isfinite(sc).all()
        assert sc_s[:, 1].mean() > sc[:, 1].mean()
    dev = next(mod.parameters()).device
    x = torch.tensor(W[:8], device=dev)
    a = torch.ones(8, M, device=dev)
    with torch.no_grad():
        mu0, _ = mod([x[:, m] for m in range(M)], a)
        x2 = x.clone()
        x2[:, 1] = 100.0
        mu1, _ = mod([x2[:, m] for m in range(M)], a)
    assert torch.allclose(mu0[1], mu1[1])                # the target's own window never enters its prediction
    erased = np.zeros((n, M), bool)
    erased[0, 1] = True
    erased[1, [0, 2]] = True
    sc_e = tr.reg_scores(mod, W, ~erased, s2=s2)
    assert np.isnan(sc_e[0, 1]) and np.isnan(sc_e[1, 1]) and np.isfinite(sc_e[0, 0])
