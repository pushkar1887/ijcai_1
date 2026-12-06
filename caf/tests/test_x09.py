"""X9 (Sleep-EDF): local-fault injector, paired transplants, padding, exogenous ranks, a 3000-sample flat critic."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x09_sleep as x9  # noqa: E402


def _night(T=700, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(T, x9.M, 1, x9.L)).astype(np.float32), rng.integers(0, 5, T)


def test_local_episodes_touch_one_channel_inside_the_episode():
    W, _ = _night()
    eps = x9.draw_local(np.random.default_rng(1), len(W))
    assert sorted(e["channel"] for e in eps) == [0, 1, 2]
    assert all(e["end"] <= len(W) and 20 <= e["end"] - e["start"] <= 120 for e in eps)
    for fam in x9.FAMILIES:
        ep = dict(eps[0], family=fam)
        Wf = W.copy()
        x9.apply_local(Wf, 0, ep)
        diff = (Wf != W).any((-1, -2))
        assert diff[ep["start"]:ep["end"], ep["channel"]].any()
        diff[ep["start"]:ep["end"], ep["channel"]] = False
        assert not diff.any(), fam


def test_transplants_common_vs_local():
    W0, y = _night()
    er0 = np.arange(len(W0), dtype=np.float32)
    pool = dict(W=np.full((4, x9.M, 1, x9.L), 7.0, np.float32), emg_rel=np.full(4, -9.0, np.float32))
    ev = x9.draw_events(np.random.default_rng(2), y, 20, 4)
    pos = [e["pos"] for e in ev]
    assert len(pos) == 20 and np.diff(pos).min() >= x9.MIN_GAP
    for e in ev:
        assert y[e["cw_src"]] != y[e["pos"]] and abs(e["cw_src"] - e["pos"]) >= x9.MIN_GAP
    for kind in x9.TRANSPLANTS:
        W, er = W0.copy(), er0.copy()
        x9.transplant(W, er, W0, er0, 0, ev, kind, pool)
        changed = (W != W0).any((-1, -2))
        assert set(np.flatnonzero(changed.any(1))) == set(pos), kind
        for e in ev:
            src = W0[e["cw_src"]] if kind.startswith("codeword") else pool["W"][e["mv_src"]]
            if kind.endswith("common"):
                assert (W[e["pos"]] == src).all() and er[e["pos"]] != er0[e["pos"]]
            else:
                assert changed[e["pos"]].sum() == 1 and (W[e["pos"], e["channel"]] == src[e["channel"]]).all()
                assert er[e["pos"]] == er0[e["pos"]]


def test_pad_unpad_roundtrip_and_fill_after_end():
    a = np.arange(10, dtype=float)[:, None]
    p = x9.pad(a, [3, 7], np.nan)
    assert p.shape == (2, 7, 1) and np.isnan(p[0, 3:]).all()
    assert (x9.unpad(p, [3, 7]) == a).all()


def test_exo_ranks_flag_amplitude_both_ways():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(2000, x9.M, 3))
    F = np.zeros((3, x9.M, 3))
    F[1, :, 0], F[2, :, 0] = 10.0, -10.0
    q = x9.exo_q(F, ref)
    assert (q[1] == 1.0).all() and (q[2] == 1.0).all() and (q[0] < 0.9).all()


def test_flat_critic_accepts_3000_samples():
    import torch
    from caf.models.nets import Critic
    c = Critic([1] * 3, L=x9.L)
    assert c.encs[0].proj.in_features == 128 * 188
    E = c.embed([torch.zeros(2, 1, x9.L) for _ in range(3)])
    assert E.shape == (2, 3, 128)
