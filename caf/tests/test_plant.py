"""The general plant field must be the TEP field when it gets TEP's sizes."""
import numpy as np

from caf.fields import plant, tep


def test_same_features_as_the_tep_field():
    g = np.random.default_rng(0)
    n = tep.HOURS * tep.H
    Z = g.standard_normal((6, n, tep.V)).cumsum(1) * 0.1 + g.standard_normal((6, n, tep.V))
    assert np.allclose(plant.level_spread(Z, tep.H), tep.s.rows(tep.s.hourly(Z)))
    N, r = tep.s.noise(Z)
    p = plant.Plant(Z, np.zeros(6), np.ones((6, tep.HOURS - 1), bool), tep.H, tep.J, np.ones(6, bool))
    assert np.allclose(r, p.ref, atol=1e-5) and np.allclose(N[..., : tep.J], p._noise(Z), atol=1e-4)


def test_field_learns_and_a_broken_sensor_stands_out():
    from caf import core
    g = np.random.default_rng(1)
    H, T, V, J = 20, 12, 6, 5
    s = g.standard_normal((90, T, 2)).cumsum(1).repeat(H, 1)
    Z = s @ g.standard_normal((2, V)) + 0.3 * g.standard_normal((90, T * H, V))
    w = np.repeat(np.arange(9), 10)
    P = plant.Plant(Z, w, np.ones((90, T - 1), bool), H, J, w == 0)
    v = core.Vouch(P.field(range(1, 8)), range(1, 8), core.Options(wait=2))
    i = np.flatnonzero(w == 8)
    y = Z[i, :, 2].copy()
    y[:, 6 * H:] += 5 * Z[..., 2].std()
    S = v.score(P.batch(i, {2: y}), "one")[:, 7:].max(1)
    assert (S.argmax(1) == 2).mean() >= 0.9 and np.median(S[:, 2]) > 2 * np.median(v.score(P.batch(i), "one").max((1, 2)))


def test_lbnl_days_keep_only_unbroken_hours():
    on = np.zeros(3 * 1440, bool)
    on[8 * 60: 18 * 60] = True
    on[1440 + 8 * 60: 1440 + 10 * 60 + 5] = True
    x, ok = plant.lbnl_days(np.zeros((len(on), 4)), on)
    assert x.shape == (3, 1440, 4) and ok.sum(1).tolist() == [9, 1, 0]
