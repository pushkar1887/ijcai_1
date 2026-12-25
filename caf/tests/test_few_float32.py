"""linear.few after the E2 fix (plan 15): the same output as before wherever the old code did not divide by zero; an input that never moves is
never a partner, also when the moments are float32 (LBNL)."""
import warnings

import numpy as np

from caf.fields import linear


def old_few(G, target, ban, npart, ridge=1e-6):
    """linear.few as frozen at the tag freeze-3."""
    c, J = G.shape[0] - 1, len(target)
    V = G[:c, :c] - np.outer(G[:c, c], G[:c, c]) / G[c, c]
    v0 = np.maximum(np.diag(V).copy(), 1e-300)
    V = np.repeat(V[None], J, 0)
    j, used, sel = np.arange(J), ban.copy(), []
    for _ in range(npart):
        dg = np.einsum("jqq->jq", V)
        gain = np.where(used | (dg < 1e-9 * v0), -1.0, V[j, target] ** 2 / np.maximum(dg, 1e-300))
        q = gain.argmax(1)
        ok = gain[j, q] > 0
        sel.append(np.where(ok, q, -1))
        used[j, q] = True
        x = V[j, :, q]
        V = V - np.where(ok, 1.0, 0.0)[:, None, None] * x[:, :, None] * x[:, None, :] / np.maximum(dg[j, q], 1e-300)[:, None, None]
    D = np.zeros((J, c + 1))
    for a in range(J):
        S = np.array([s[a] for s in sel if s[a] >= 0] + [c])
        D[a, S] = -np.linalg.solve(G[np.ix_(S, S)] + ridge * np.eye(len(S)), G[S, target[a]])
        D[a, target[a]] += 1.0
    return D


def moments(g, n, c, dtype, dead=(), copies=()):
    X = g.normal(size=(n, c)) @ g.normal(size=(c, c)) * 0.3 + g.normal(size=c)
    for d in dead:
        X[:, d] = 2.5                                                       # never moves
    for a, b in copies:
        X[:, b] = X[:, a]                                                   # an exact copy: no variance left once a is used
    A = np.c_[X, np.ones(n)].astype(dtype)
    return A.T @ A / n


def run(f, G, target, ban, npart):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        D = f(G, target, ban, npart)
    return D, len(w)


def test_identical_wherever_the_old_code_did_not_divide_by_zero():
    g, seen = np.random.default_rng(0), 0
    for rep in range(60):
        c = int(g.integers(4, 14))
        dtype = (np.float64, np.float32)[rep % 2]
        dead = tuple(g.choice(c, int(g.integers(0, 3)), replace=False)) if rep % 3 == 0 else ()
        copies = ((0, 1),) if rep % 5 == 0 else ()
        G = moments(g, 400, c, dtype, dead, copies)
        target = np.arange(c)
        ban = np.eye(c, dtype=bool) | (g.random((c, c)) < 0.2)
        D0, w0 = run(old_few, G, target, ban, 4)
        D1, w1 = run(linear.few, G, target, ban, 4)
        assert w1 == 0
        if w0 == 0:
            assert np.array_equal(D0, D1)                                   # bit for bit
            seen += 1
    assert seen >= 30


def test_an_input_that_never_moves_is_no_partner_in_float32():
    g = np.random.default_rng(1)
    G = moments(g, 2000, 10, np.float32, dead=(3, 7))
    target, ban = np.arange(10), np.eye(10, dtype=bool)
    D0, w0 = run(old_few, G, target, ban, 4)
    D1, w1 = run(linear.few, G, target, ban, 4)
    D64, _ = run(linear.few, G.astype(np.float64), target, ban, 4)
    assert w0 > 0 and w1 == 0                                               # the old code divided by zero here
    for a in range(10):
        if a not in (3, 7):
            assert set(np.flatnonzero(D1[a, :-1])) == set(np.flatnonzero(D64[a, :-1]))
            assert not ({3, 7} & set(np.flatnonzero(D1[a, :-1])))
        else:                                                               # a constant target: partners only by rounding, with nothing to add
            assert np.isfinite(D1[a]).all() and np.abs(np.delete(D1[a, :-1], a)).max() < 1e-3
    assert sum(len(np.flatnonzero(D0[a, :-1])) for a in range(10)) < sum(len(np.flatnonzero(D1[a, :-1])) for a in range(10))
