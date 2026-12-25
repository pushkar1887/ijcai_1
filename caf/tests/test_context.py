"""Known answers for R4-B, scales by context (plan 5.13): context categories per part, each with its own factor on the scales. Options.context
= 0 is VOUCH-2 exactly (the tests of test_core.py, test_vouch2.py and test_diag.py run that path)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from caf import core
from caf.fields.linear import Linear
from caf.tests.test_core import broken, field, toy

V2C = core.Options(shape="window", combine="fisher", wait=0, context=5)


def busy(g, K, M=6, runs=3, T=40, tau=.02, worlds=None):
    """M sensors see one hidden signal; the healthy relation errors grow with an activity level shared by all sensors (log-normal per
    window), which every sensor also reports, with its own noise, in A's second group (as the plant's hourly spreads). The worlds' gains
    differ by tau; a large tau adds errors that do not follow the activity."""
    data = {}
    for w in worlds or range(K):
        b = 1 + tau * g.normal(size=M)
        a = np.exp(.7 * g.normal(size=(runs, T, 1)))
        x = g.normal(size=(runs, T, 1)) * b + .2 * a * g.normal(size=(runs, T, M))
        act, one = np.log(a) + .2 * g.normal(size=(runs, T, M)), np.ones((runs, T, 1))
        data[w] = dict(A=np.stack([np.concatenate([x, one], -1), np.concatenate([act, one], -1)]), own={}, ok=np.ones((runs, T), bool))
    return data


def busy_field(data, M=6):
    i = np.arange(M)[:, None]
    fd = Linear(data, M, [i], [i], npart=3)
    fd.act = (1, np.arange(M))
    return fd


def test_context_needs_the_window_shape_an_activity_and_the_contexts():
    with pytest.raises(ValueError, match="shape"):
        core.Options(context=5)                                             # the frozen shape "world" has no window quantiles
    data = toy(np.random.default_rng(5), 3)
    fd = field(data)
    with pytest.raises(AttributeError, match="act"):
        fd.activity(data[0])
    with pytest.raises(TypeError, match="activity"):
        core.activity_norm(SimpleNamespace(data=data), [0, 1])
    with pytest.raises(ValueError, match="context"):
        core.learn(fd, fd.fit([0, 1]), [fd.errors(fd.fit([1]), data[0]), fd.errors(fd.fit([0]), data[1])], V2C)


def test_linear_activity_is_the_chosen_columns_as_float_and_missing_where_not_ok():
    data = busy(np.random.default_rng(6), 2)
    d = data[0]
    d["A"], d["ok"][0, :3] = d["A"].astype(np.float32), False
    a = busy_field(data).activity(d)
    assert a.dtype == np.float64 and a.shape == d["ok"].shape + (6,)
    assert np.isnan(a[0, :3]).all() and np.array_equal(a[d["ok"]], d["A"][1][d["ok"]][:, :6].astype(float))


def test_factors_rise_with_activity_and_even_out_the_healthy_errors():
    """Healthy errors grow with the activity: with five categories the factors rise with the category, and in a new world the 0.99 point of
    the largest scaled error per window is far more even across categories than with one scale."""
    g = np.random.default_rng(0)
    data = busy(g, 12, runs=4, T=60)
    new = busy(g, 1, runs=20, T=60, worlds=[99])[99]
    fd = busy_field(data)
    f, f0 = (core.Vouch(fd, range(12), replace(V2C, context=k)).one for k in (5, 0))
    p, p0 = f.parts[0], f0.parts[0]
    assert (np.diff(p.f) > 0).all() and p.f[0] < .5 and p.f[-1] > 1.2
    assert np.array_equal(p.s, p0.s) and np.array_equal(p.sets[0][1], p0.sets[0][1])     # scales and spans as in VOUCH-2
    x = fd.errors(f.model, new)["between"].reshape(-1, 6)
    c = core.context(fd, f.norm, new).ravel()
    cat = np.searchsorted(p.edges, c, side="right")
    on, off = (core.scaled(x, p.s) / k[:, None] for k in (p.factor(c), np.ones(len(c))))
    assert np.array_equal(core.best_set(on, p.sets[0][1], 6)[0], core.best_set(off, p.sets[0][1], 6)[0])   # the same sensor explains best
    on, off = np.abs(on).max(1), np.abs(off).max(1)
    spread = [np.ptp(np.log([np.quantile(q[cat == b], .99) for b in range(5)])) for q in (on, off)]
    assert spread[0] < .5 * spread[1]
    assert np.array_equal(f.score(new, detail=True)[1].ravel(), on)        # "can't tell" sees the same scaled errors


def test_a_factor_is_the_category_scale_over_the_pooled_one_for_relations_and_for_a_common_kind():
    g = np.random.default_rng(8)
    Cn, ok = [g.random(100) for _ in range(3)], [np.ones(100, bool)] * 3
    edges = [core.pooled_quantile(Cn, b / 5) for b in range(1, 5)]
    X = [((np.searchsorted(edges, c, side="right") + 1.0)[:, None] * [1.0, 2.0, 3.0])[None] for c in Cn]     # errors grow with the category
    e, f = core.context_scales(X, np.array([5.0, 10.0, 15.0]), ok, Cn, V2C, 0.0, False)               # s: the pooled 0.99 points
    assert np.array_equal(e, edges) and np.allclose(f, np.arange(1, 6) / 5)
    _, f = core.context_scales(X, np.full(3, 5 * 14 ** .5 + 1e-9), ok, Cn, V2C, 0.0, True)            # joint: the length of 5 (1, 2, 3)
    assert np.allclose(f, np.arange(1, 6) / 5)
    _, f = core.context_scales(X, np.array([5.0, np.inf, np.inf]), ok, Cn, V2C, 0.0, False)
    assert np.allclose(f, np.arange(1, 6) / 5)                              # relations without a scale have no say


def test_one_category_is_vouch2_bit_for_bit():
    """With one category every factor is the pooled scale over itself, exactly 1, so the scores are VOUCH-2's: the factors are learned from
    the same windows and numbers as the scales, also for the joint kind and a longer window."""
    g = np.random.default_rng(9)
    data = busy(g, 10, runs=2, T=20)
    i, out = np.arange(6)[:, None], []
    for k in (0, 1):
        fd = Linear({w: data[w] for w in range(9)}, 6, [i], [i], npart=3, kinds=("between", "joint"))
        fd.act = (1, np.arange(6))
        v = core.Vouch(fd, range(9), replace(V2C, kinds=("between", "joint"), windows=(1, 4), smax=2, context=k))
        out.append((v.scores(broken(data[9], 1, 2.0), ("one", "all", "plus")), v.peaks, v.one.score(data[9], detail=True)))
    assert all((p.f == 1).all() for p in v.one.parts)
    (a, pa, da), (b, pb, db) = out
    assert all(np.array_equal(a[u], b[u]) for u in a) and all(np.array_equal(x, y) for x, y in zip(pa + list(da), pb + list(db)))


def test_a_category_that_one_world_reaches_and_a_window_without_context_keep_factor_one():
    g = np.random.default_rng(1)
    X = [g.normal(size=(1, 50, 3)) * k for k in (1.0, 1.0, 3.0)]
    ok, Cn = [np.ones(50, bool)] * 3, [np.zeros(50), np.zeros(50), np.linspace(0, 10, 50)]       # only world 2 reaches the top fifth
    edges, f = core.context_scales(X, np.ones(3), ok, Cn, V2C, 1e-9, False)
    assert np.allclose(edges, [0, 0, 0, 10 * 19 / 49]) and (f[[0, 1, 2, 4]] == 1).all() and f[3] > 1.5
    _, f1 = core.context_scales(X, np.ones(3), ok, [np.full(50, np.nan)] * 3, V2C, 1e-9, False)
    assert (f1 == 1).all()                                                  # nobody has a context: VOUCH-2
    p = core.Part("x", 1, np.ones(3), np.ones(3, bool), [], edges=np.arange(4.0), f=10.0 * np.arange(1, 6))
    assert p.factor(np.array([np.nan, -5, .5, 1, 3.5, np.inf])).tolist() == [1, 10, 20, 30, 50, 1]


@pytest.mark.parametrize("wild", [[3], [2, 3]])
def test_a_wild_sensor_moves_the_context_at_most_by_the_spread_of_the_healthy_signals(wild):
    g = np.random.default_rng(2)
    data = busy(g, 9)
    fd = busy_field(data)
    norm = core.activity_norm(fd, range(8))
    new = data[8]
    c0 = core.context(fd, norm, new)
    healthy = np.delete((fd.activity(new) - norm[0]) / norm[1], wild, -1)
    for size in (1e6, -1e6):
        A = new["A"].copy()
        A[1][..., wild] = size
        c1 = core.context(fd, norm, dict(new, A=A))
        assert (np.abs(c1 - c0) <= np.ptp(healthy, -1) + 1e-12).all()
        assert (healthy.min(-1) <= c1).all() and (c1 <= healthy.max(-1)).all()


def test_score_uses_the_contexts_and_factors_that_learning_used():
    """Errors that do not depend on the worlds (as in the ICU, split): a fit's scores of its own worlds are the raw scores it learned from,
    so with one part and combine 'max' the healthy qw point of the score is exactly 1, also at window length 2 (mean context)."""
    g = np.random.default_rng(4)
    data = busy(g, 8)
    fd = busy_field(data)
    fd.refit = False
    opt = replace(V2C, combine="max", kinds=("between",), windows=(2,))
    f = core.Vouch(fd, range(8), opt, split=True).one
    p, ok = f.parts[0], [np.isfinite(core.prepare(fd.errors(f.model, data[w])["between"], 2, False)).any(-1).ravel() for w in range(4)]
    assert np.ptp(p.f) > .5 and p.g > core.G_MIN
    assert abs(core.pooled_quantile([f.score(data[w]).max(-1).ravel()[o] for w, o in zip(range(4), ok)], opt.qw) - 1) < 1e-12


def test_context_keeps_the_exact_promise_in_new_worlds():
    """Categories and factors come from the worlds of each fit only, so a new world and the left-out ones stay exchangeable (T1)."""
    g, bad = np.random.default_rng(3), []
    for _ in range(60):
        data = busy(g, 10, runs=2, T=8, tau=.3)
        v = core.Vouch(busy_field({w: data[w] for w in range(9)}), range(9), replace(V2C, windows=(1, 2)))
        bad.append((v.score(data[9], "all").max((1, 2)) > v.cut(.2, "all")).mean())
    assert np.mean(bad) <= .2 + 2 * np.std(bad) / 60 ** .5


def test_a_broken_sensor_is_still_named_with_context():
    g = np.random.default_rng(0)
    data = toy(g, 12)
    fd = field({w: data[w] for w in range(11)})
    fd.act = (0, np.arange(5))                                              # the readings: the broken one is among them
    v = core.Vouch(fd, range(11), replace(V2C, smax=2))
    for use in ("one", "all"):
        i, nm = core.first_blame(v.score(broken(data[11], 2, 6.0), use), v.cut(.2, use), np.zeros(4, int), 12)
        assert (i >= 0).all() and nm[:, 2].all() and nm.sum() == 4
    data = busy(g, 12)
    v = core.Vouch(busy_field({w: data[w] for w in range(11)}), range(11), replace(V2C, smax=2, windows=(1, 4)))
    i, nm = core.first_blame(v.score(broken(data[11], 4, 3.0), "all"), v.cut(.2, "all"), np.zeros(3, int), 40)
    assert (i >= 0).all() and nm[:, 4].all() and nm.sum() == 3
