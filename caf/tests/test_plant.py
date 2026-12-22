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


def test_a_fault_that_always_trips_in_the_first_hour_is_no_world():
    """Mode 4 fault 7 of the fresh plant trips within 1 h in every run: it must leave training and testing, the folds must stay put."""
    from caf import bench_fresh
    live = [[1] * 16, [1] * 11 + [2] + [1] * 4, [24] * 16, [1] * 12 + [24] * 4]
    assert bench_fresh.no_window([5, 6, 7, 8], live, 12) == [5, 8]
    B = object.__new__(bench_fresh.MmTepBench)
    B.faults, B.dropped = list(range(1, 11)), [3]
    tr, te = B.worlds(2)                                                    # every fifth fault from the third: 3 and 8
    assert te == [8] and sorted(tr) == [1, 2, 4, 5, 6, 7, 9, 10]


def test_mm_plant_cuts_raw_samples_at_the_trip_and_keeps_the_errors():
    """The fresh plant field must give the errors of the general one, and hand the learned baselines nothing after a trip."""
    from caf import bench_fresh
    g = np.random.default_rng(2)
    H, T, V, J = 20, 8, 6, 5
    Z = g.standard_normal((12, T * H, V)).cumsum(1) * 0.1
    w, live = np.repeat([0, 1, 2], 4), np.array([8] * 10 + [5, 3])
    ok = np.arange(1, T)[None] < live[:, None]
    a = plant.Plant(Z, w, ok, H, J, w == 0)
    b = bench_fresh.MmPlant(Z, w, ok, H, J, w == 0, live=live)
    y = Z[[10, 11], :, 2] + 3.0
    da, db = a.batch([10, 11], {2: y}), b.batch([10, 11], {2: y})
    assert np.allclose(da["A"], db["A"]) and all(np.allclose(da["own"][k], db["own"][k]) for k in da["own"])
    assert db["raw_n"].tolist() == [100, 60] and (db["raw"][0, 100:] == 0).all() and (db["raw"][1, 60:] == 0).all()
    assert np.allclose(db["raw"][0, :100, 2], y[0, :100]) and np.allclose(db["raw"][1, :60, 3], Z[11, :60, 3])
    fd = b.field([1, 2])
    assert fd.spw == H and fd.skip == 1 and (fd.raw_owner == np.r_[np.arange(J), [-1]]).all()
