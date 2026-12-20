"""Weighting rules (plan 5.6 and 8.2) on small made-up classifiers."""
import numpy as np
import torch

from caf import weights as w


def toy(seed=0, n=3000, M=4, K=3, sharp=2.0):
    g = np.random.default_rng(seed)
    y = g.integers(0, K, n)
    z = g.standard_normal((n, M, K))
    z[np.arange(n)[:, None], np.arange(M)[None], y[:, None]] += sharp
    return z[None], y[None], g


def test_removing_a_broken_sensor_gives_the_fusion_of_the_others():
    z, y, g = toy()
    bad = np.zeros(z.shape[:-1], bool)
    bad[..., 1] = True
    q = z.copy()
    q[..., 1, :] = 50 * g.standard_normal(q[..., 1, :].shape)
    assert (w.fuse(q, w.known(bad)) == w.fuse(np.delete(z, 1, 2), np.ones((1, 3000, 3)))).all()
    assert (w.fuse(q, w.equal(q)) == y).mean() + 0.15 < (w.fuse(q, w.known(bad)) == y).mean()


def test_rules_stay_in_range_and_removal_never_removes_everyone():
    z, _, g = toy(1)
    for f in (w.certainty, w.energy):
        v = f(z)
        assert v.shape == z.shape[:-1] and np.isfinite(v).all() and (v > 0).all()
    assert w.from_trust(np.array([0.0, 0.1, 1.0])).tolist() == [0.25, 0.25, 1.0]
    assert (w.removal(np.zeros((2, 5, 4))) == 1).all()


def test_sagha_drops_the_contradicting_sensor_and_rarely_a_healthy_one():
    z, _, g = toy(2, sharp=4.0)
    rule = w.Sagha().fit(z)
    assert w.Sagha.__call__(rule, toy(3, sharp=4.0)[0]).mean() > 0.9
    q = toy(4, sharp=4.0)[0]
    q[..., 2, :] = np.roll(q[..., 2, :], 1, -1)                             # says the wrong class, as sure as the others
    v = rule(q)
    assert v[..., 2].mean() < v[..., [0, 1, 3]].mean() - 0.3


def test_sagha_fails_when_the_broken_sensor_is_also_overconfident():
    """Known weakness of W5, kept as a fact about the baseline: a loud wrong sensor owns the fused answer, so healthy ones look wrong."""
    rule = w.Sagha().fit(toy(2, sharp=4.0)[0])
    q = toy(4, sharp=4.0)[0]
    q[..., 2, :] = np.roll(q[..., 2, :], 1, -1) * 3
    v = rule(q)
    assert v[..., 2].mean() > v[..., [0, 1, 3]].mean() - 0.1


def test_pdf_weights_follow_the_confidence_net():
    u, z = torch.tensor([[0.9, 0.1, 0.5]]), torch.zeros(1, 3, 4)
    z[..., 0] = 2.0
    v = w.pdf_weights(u, z)
    assert torch.allclose(v.sum(-1), torch.ones(1)) and v[0, 0] > v[0, 2] > v[0, 1]


def test_heads_train_in_every_mode():
    g = np.random.default_rng(5)
    y = g.integers(0, 3, 900)
    X = g.standard_normal((900, 3, 6))
    X[np.arange(900), :, y] += 2.5
    for mode in ("plain", "qmf", "pdf", "broken"):
        run = w.train_heads(X, y, np.ones(900), 3, mode, epochs=8, bad=g.standard_normal(X.shape) * 5 if mode == "broken" else None)
        z, u = run(X[None])
        assert z.shape == (1, 900, 3, 3) and u.shape == (1, 900, 3) and ((u > 0) & (u < 1)).all()
        assert (w.fuse(z, w.equal(z)) == y[None]).mean() > 0.85, mode
