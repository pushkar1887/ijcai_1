"""R4-A (plan 5.13): the copy check (caf/fields/copycheck.py) and its place in the three fields. Made-up data only."""
import numpy as np
import pytest

from caf.fields import copycheck as cc


def brute(x, L, starts):
    """Reference: every candidate start one by one, block means from the samples, first index on ties. Best: s + 2L <= t; second: any
    s + L <= t off the zone |s - s1| < ceil(L / 4)."""
    x = x[:, None] if x.ndim == 1 else x
    k, P = cc.blocks(L)
    e = -(-L // 4)
    bm = lambda s: x[s:s + P * k].reshape(P, k, -1).mean(1)                 # noqa: E731
    out = {a: [] for a in ("d1", "s1", "d2", "s2")}
    for t in starts:
        D = np.array([np.sqrt(((bm(t) - bm(s)) ** 2).mean()) for s in range(t - L + 1)])
        D1 = D[: max(t - 2 * L + 1, 0)]
        s1 = int(D1.argmin()) if len(D1) else -1
        D2 = np.where(np.abs(np.arange(len(D)) - s1) < e, np.inf, D)
        s2 = int(D2.argmin()) if s1 >= 0 and np.isfinite(D2.min()) else -1
        for a, v in (("d1", D[s1] if s1 >= 0 else np.nan), ("s1", s1), ("d2", D2[s2] if s2 >= 0 else np.nan), ("s2", s2)):
            out[a].append(v)
    return {a: np.array(v) for a, v in out.items()}


@pytest.mark.parametrize("fast", [False, True])
def test_search_finds_what_trying_every_start_finds(fast):
    g = np.random.default_rng(1)
    later = 0
    for C, L in ((1, 20), (3, 20), (1, 64), (3, 64), (3, 100), (1, 128), (3, 256)):
        n = int(g.integers(4 * L, 12 * L))
        x = g.standard_normal((n, C)).cumsum(0) * 0.1 + g.standard_normal((n, C))
        k, P = cc.blocks(L)
        t = np.sort(g.choice(n - P * k + 1, 12, replace=False))
        ref, st = brute(x, L, t), cc.search(x, L, t, fast=fast, chunk=5)
        assert (st["s1"] == ref["s1"]).all() and (st["s2"] == ref["s2"]).all(), (C, L)
        assert np.allclose(st["d1"], ref["d1"], rtol=1e-12, atol=1e-14, equal_nan=True)
        assert np.allclose(st["d2"], ref["d2"], rtol=1e-12, atol=1e-14, equal_nan=True)
        later += ((ref["s2"] + 2 * L > t) & (ref["s1"] >= 0)).sum()        # second matches in the stretch just before the window
    assert later >= 5
    x = g.standard_normal((40, 64, 3))                                      # several streams of one length at once
    st = cc.search(x, 20, [0, 30, 40, 44])
    assert st["s1"].shape == (40, 4) and (st["s1"][:, :2] == -1).all() and (st["s1"][:, 2] == 0).all()     # 30 - 2 * 20 < 0: no best match
    assert (st["s2"][:, :2] == -1).all() and (st["s2"][:, 2:] >= 0).all() and (cc.own(st)[:, :2] == 0).all()
    one = cc.search(x[7], 20, [0, 30, 40, 44])
    assert all(np.array_equal(st[a][7], one[a], equal_nan=True) for a in cc.KEYS)


@pytest.mark.parametrize("fast", [False, True])
def test_an_exact_copy_gets_the_cap_and_noise_on_it_stays_below(fast):
    g = np.random.default_rng(2)
    for C, L in ((1, 20), (3, 256), (1, 4000)):
        k, P = cc.blocks(L)
        n = 12 * L
        x = g.standard_normal((n, C)).cumsum(0) * 0.05 + g.standard_normal((n, C)) + 9.81
        t0, lag = 10 * L, int(g.integers(3 * L, 9 * L))                    # a replay from at least three windows back
        y = x.copy()
        y[t0:t0 + L] = x[t0 - lag:t0 - lag + L]
        st = cc.search(y, L, [t0], fast=fast)
        assert st["s1"][0] == t0 - lag and st["d1"][0] == 0.0 and cc.own(st)[0] == cc.CAP
        z = y.copy()
        z[t0:t0 + L] += 0.02 * g.standard_normal((L, C))                      # replay with fresh white noise: large, below the cap
        c = cc.own(cc.search(z, L, [t0], fast=fast))[0]
        assert 1.5 < c < cc.CAP, (C, L, c)
        w = x.copy()
        w[t0:t0 + L] = x[t0 - 3 * L // 2:t0 - L // 2]                        # a copy of the stretch just before: a second match only
        st = cc.search(w, L, [t0], fast=fast)
        assert st["s2"][0] == t0 - 3 * L // 2 and st["d2"][0] == 0.0 and cc.own(st)[0] == 0.0


def test_constant_and_periodic_streams_carry_no_copy():
    g = np.random.default_rng(3)
    L, t = 64, np.arange(4, 30) * 64
    assert (cc.own(cc.search(np.full((2000, 3), 9.81), L, t)) == 0).all()                       # d2 = 0: fits everywhere
    i = np.arange(2000)
    x = np.c_[np.sin(2 * np.pi * i / 37.3), np.cos(2 * np.pi * i / 37.3)] + 0.01 * g.standard_normal((2000, 2))
    c = cc.own(cc.search(x, L, t))
    assert c.max() < 0.5 and np.median(c) < 0.15                            # many equally good matches: best / second best near 1
    v = cc.evidence([x[:, :1], x[:, 1:]], [0, 0], L, t)                     # one sensor's two signals: no synchronisation between them
    assert np.array_equal(v[:, 0], cc.own(cc.search(x[:, :1], L, t)))


@pytest.mark.parametrize("fast", [False, True])
def test_a_signal_that_moves_somewhere_new_is_no_copy_of_its_own_first_window(fast):
    """Amendment of 2026-12-25: the best match lies at least two windows back. Before it, the second window of a stuck stretch matched its
    first window exactly while every other match lay in the exclusion zone, so it got the cap; a level shift did the same, weaker."""
    g = np.random.default_rng(11)
    L, n, a = 64, 64 * 40, 64 * 24
    t = np.arange(a // L, n // L) * L                                       # every window from the fault's start on
    x = g.standard_normal((n, 3)).cumsum(0) * 0.05 + g.standard_normal((n, 3))
    stuck = x.copy()
    stuck[a:] = x[a - 1]                                                    # stuck at the last reading
    c = cc.own(cc.search(stuck, L, t, fast=fast))
    assert (c[1:] == 0).all() and c[0] < 0.1, c[:3]                         # from the second window on a second match is exact (d2 = 0);
    assert not np.signbit(c).any()                                          # the first is only compared with healthy readings
    shift = x.copy()
    shift[a:] += 10.0                                                       # a large bias
    c = cc.own(cc.search(shift, L, t, fast=fast))
    assert (c[1:3] < 0.7).all() and np.median(c) < 0.2, c[:4]


def test_a_healthy_return_to_a_stretch_seen_before_is_no_copy():
    """A then B then A again (a person going back to an activity): the return matches many stretches of A about equally well."""
    g = np.random.default_rng(12)
    L = 64
    i = np.arange(40 * L)
    A = np.c_[np.sin(2 * np.pi * i / 50), np.cos(2 * np.pi * i / 50), np.sin(2 * np.pi * i / 125)] + 0.3 * g.standard_normal((len(i), 3))
    B = 2 * np.c_[np.sin(2 * np.pi * i / 23), np.sin(2 * np.pi * i / 31), np.cos(2 * np.pi * i / 23)] + 3 + 0.3 * g.standard_normal((len(i), 3))
    x = np.r_[A[:20 * L], B[:10 * L], A[20 * L:]]
    t = (30 + np.arange(5)) * L                                             # the return and the four windows after it
    for fast in (False, True):
        c = cc.own(cc.search(x, L, t, fast=fast))
        assert (c < 0.3).all(), c


def test_a_moment_that_two_sensors_repeat_counts_for_nobody():
    g = np.random.default_rng(4)
    L, n, t0, s = 64, 3000, 2500, 700
    a, b, c = (g.standard_normal((n, 3)) for _ in range(3))
    a[t0:t0 + L], b[t0:t0 + L] = a[s:s + L], b[s:s + L]                     # sensors 0 and 1 both repeat [700, 764)
    v = cc.evidence([a, b, c], [0, 1, 2], L, [t0])[0]
    assert (v[:2] == 0).all() and v[2] < 0.5
    v = cc.evidence([a, b, c], [0, 0, 2], L, [t0])[0]                       # the same sensor's other signal does not count
    assert (v[:2] == cc.CAP).all()
    a2 = a.copy()
    a2[t0:t0 + L] = a[s + 300:s + 300 + L]                                  # only sensor 0, at another start
    v = cc.evidence([a2, b, None], [0, 1, 2], L, [t0])[0]
    assert v[0] == cc.CAP and v[1] == cc.CAP and np.isnan(v[2])             # a missing stream: NaN, and no say on the others


def test_only_the_past_counts():
    g = np.random.default_rng(5)
    L, t = 64, np.array([640, 1280, 1920])
    x = g.standard_normal((3000, 3))
    y = x.copy()
    y[1920 + L:] = g.standard_normal((len(y) - 1920 - L, 3))               # after the last window
    y[1400:1410] += 5.0                                                     # inside the past of window 1920 only
    sx, sy = cc.search(x, L, t), cc.search(y, L, t)
    for a in cc.KEYS:
        assert np.array_equal(sx[a][:2], sy[a][:2])
    v = cc.evidence([x[:, :2], x[:, 2:]], [0, 1], L, t), cc.evidence([y[:, :2], y[:, 2:]], [0, 1], L, t)
    assert np.array_equal(v[0][:2], v[1][:2])


def test_a_stream_set_without_any_signal_has_no_copy_number():
    """An ICU event whose four channels are all missing (VitalDB has one, left out of its test) gets NaN instead of an error."""
    v = cc.evidence([None] * 4, np.arange(4), 64, [512, 576])
    assert v.shape == (2, 4) and np.isnan(v).all()
    x = np.random.default_rng(6).standard_normal(1000)
    w = cc.evidence([x, None, None, None], np.arange(4), 64, [512, 576])
    assert np.isfinite(w[:, 0]).all() and np.isnan(w[:, 1:]).all()


def test_ffill_carries_the_last_reading():
    x = np.array([[np.nan, np.nan, 1.0], [2.0, np.nan, np.nan], [np.nan, np.nan, 3.0], [4.0, np.nan, np.nan]])
    assert np.array_equal(cc.ffill(x), np.array([[2.0, 0, 1], [2, 0, 1], [2, 0, 3], [4, 0, 3]]))


# ------------------------------------------------------------------------------------------------ wearables
def people(g, M=3, runs=3):
    from caf.fields import imu
    T = imu.BLOCK * 256 * runs
    s = np.sin(np.arange(T) / 40.0)[:, None, None]
    return {p: np.concatenate([g.normal(0, 1, (T, M, 3)) + s + [0, 0, 9.81], g.normal(0, .3, (T, M, 3))], -1).astype(np.float32)
            for p in (1, 2, 3)}


def test_imu_copy_of_a_faulty_run_is_a_search_of_the_changed_recording():
    from caf.data import faults
    from caf.fields import imu
    g = np.random.default_rng(6)
    X = people(g)
    L, a = 256, imu.BLOCK * 256 + 5 * 256                                   # faults start in run 1 (of 3)
    X[1][5000:5100, 2, 3:] = np.nan                                         # a gap: the check carries the last reading
    X[1][a + 300:a + 340, 1, :3] = np.nan                                   # a gap inside a fault
    X[1][: a + 100, 2, 3] = np.nan                                          # a channel whose first reading comes after the fault's start
    I = imu.Imu(X, 100)
    I.copy = True
    t = np.arange(imu.BLOCK, 2 * imu.BLOCK) * L
    healthy = I.batch(1)["own"]["copy"]
    assert np.array_equal(healthy, I._copies(1)[1].reshape(3, imu.BLOCK, 3, 2)) and np.isfinite(healthy).all()
    for m, cols, name in ((0, slice(0, 3), "replay"), (1, slice(0, 6), "bias"), (2, slice(3, 6), "noise")):
        f = faults.draw(name, g, "large", a, a + 20 * L, len(X[1]), 100, win=L, ramp=20 * L, min_lag=20 * L)
        b = I.batch(1, [1], [{m: [(cols, f)]}])
        z = np.array(X[1][:, m], float)                                     # from scratch: the whole recording with the fault in place
        z[f["a"]:f["b"], cols] = faults.segment(X[1][:, m, cols], f, I.mu[m, cols], I.sd[m, cols])
        S = [cc.ffill((z if j // 2 == m else X[1][:, j // 2])[:, imu.GROUPS[j % 2]]) for j in range(6)]
        v = cc.evidence(S, np.repeat(np.arange(3), 2), L, t).reshape(imu.BLOCK, 3, 2)
        assert np.array_equal(b["own"]["copy"][0], v), name
        inside, before = (t >= f["a"]) & (t + L <= f["b"]), t + L <= f["a"]
        if name == "replay":
            assert (v[inside, 0, 0] == cc.CAP).all() and v[before, 0, 0].max() < 1.5
        assert np.array_equal(b["own"]["copy"][0, before], healthy[1, before])     # windows before the fault, with their past, do not move


def test_imu_without_copy_is_bit_for_bit_what_it_was():
    from caf.baselines import classic
    from caf.data import faults
    from caf.fields import imu
    g = np.random.default_rng(7)
    X = people(g, runs=2)
    off, on = imu.Imu(X, 100), imu.Imu(X, 100)
    on.copy = True
    L, a = off.L, imu.BLOCK * off.L + 3 * off.L
    f = faults.draw("bias", g, "large", a, a + 20 * L, len(X[2]), 100, win=L, ramp=20 * L, min_lag=20 * L)
    for args in ((2,), (2, [1], [{1: [(slice(0, 6), f)]}])):
        bo, bn = off.batch(*args), on.batch(*args)
        assert set(bn["own"]) == {"inside", "copy"} and set(bo["own"]) == {"inside"}
        for key in ("A", "ok"):
            assert np.array_equal(bo[key], bn[key])
        assert np.array_equal(bo["own"]["inside"], bn["own"]["inside"], equal_nan=True) and bo["raw"] is bn["raw"] is None
    fo, fn = off.field([1, 2]), on.field([1, 2])
    assert fn.kinds == fo.kinds + ("copy",) and fn.flat_kinds == fo.flat_kinds == ("inside",) and fn.floor["copy"] == 0.02
    assert (fn.owner == fo.owner).all() and (fn.col_types == fo.col_types).all() and np.array_equal(fn.act[1], fo.act[1])
    assert fo.act[0] == 0 and fo.act[1].tolist() == [3, 4, 8, 9, 13, 14]
    d = on.batch(3)
    assert np.array_equal(fn.flat(d), fo.flat(off.batch(3)), equal_nan=True)                 # the baselines see the same features
    eo, en = fo.errors(fo.fit([1, 2]), off.batch(3)), fn.errors(fn.fit([1, 2]), d)
    assert all(np.array_equal(eo[k], en[k], equal_nan=True) for k in fo.kinds) and en["copy"].shape == (2, imu.BLOCK, 6)
    B2 = classic.Count()
    assert np.array_equal(B2.score(fo, B2.fit(fo, [1, 2]), off.batch(3)), B2.score(fn, B2.fit(fn, [1, 2]), d))    # copy stays out of B2


# ------------------------------------------------------------------------------------------------ plant
def plant_runs(g, N=24, T=10, H=20, V=6):
    s = g.standard_normal((N, T * H, 2)).cumsum(1) * 0.2
    return s @ g.standard_normal((2, V)) + 0.3 * g.standard_normal((N, T * H, V))


def test_plant_copy_names_a_replayed_sensor_and_its_cache_changes_nothing():
    from caf.baselines import classic
    from caf.fields import plant
    g = np.random.default_rng(8)
    H, T, J = 20, 10, 5
    Z = plant_runs(g, T=T, H=H)
    w = np.repeat(np.arange(3), 8)
    P = plant.Plant(Z, w, np.ones((24, T - 1), bool), H, J, w == 0)
    fd = P.field([1], kinds=("between", "floor", "shape", "copy"))
    assert fd.kinds[-1] == "copy" and fd.floor["copy"] == 0.05 and fd.flat_kinds == ("floor", "shape") and fd.act[0] == 1
    i = np.flatnonzero(w == 2)
    y = Z[i, :, 3].copy()
    y[:, 6 * H:8 * H] = Z[i, 2 * H:4 * H, 3]                                # sensor 3 replays hours 2-3 in hours 6-7
    b = P.batch(i, {3: y, 1: Z[i, :, 1]})                                   # sensor 1 "changed" to what it was
    v = b["own"]["copy"]
    assert v.shape == (8, T - 1, J, 1) and np.isfinite(v).all()
    assert (v[:, 5:7, 3, 0] > cc.CAP - 0.1).all() and np.median(v[:, :, [0, 1, 2, 4]]) < 0.5      # window t = hour t + 1; the cap less
    assert np.median(v[:, :5, 3]) < 0.5                                     # what another sensor repeats at the same start
    Z2 = Z.copy()
    Z2[i, :, 3] = y
    P2 = plant.Plant(Z2, w, np.ones((24, T - 1), bool), H, J, w == 0)
    P2.copy = True
    assert np.array_equal(P2.batch(i)["own"]["copy"], v)                    # the same as a search of the changed runs from scratch
    Q = plant.Plant(Z, w, np.ones((24, T - 1), bool), H, J, w == 0)
    fq = Q.field([1])
    bq = Q.batch(i, {3: y, 1: Z[i, :, 1]})
    assert set(b["own"]) - set(bq["own"]) == {"copy"} and np.array_equal(bq["A"], b["A"])
    assert all(np.array_equal(bq["own"][k], b["own"][k]) for k in bq["own"]) and (fq.act[1] == np.arange(J)).all()
    B2 = classic.Count()
    assert np.array_equal(B2.score(fq, B2.fit(fq, [1]), bq), B2.score(fd, B2.fit(fd, [1]), b))   # copy stays out of B2


# ------------------------------------------------------------------------------------------------ ICU
def test_icu_copy_kind_only_where_every_event_carries_it():
    from caf.fields.icu import Icu, NIN, NQ
    g = np.random.default_rng(9)

    E = {w: [dict(rel=np.abs(g.normal(size=(6, 5))) * 5, ins=g.normal(size=(4, NIN + NQ)), calm_rel=np.abs(g.normal(size=(7, 6, 5))) * 5,
                  calm_in=g.normal(size=(7, 4, NIN + NQ)))] for w in range(6)}
    a = Icu(E)
    c = Icu({w: [e | {"copy": np.array([0.1, 6.9, np.nan, 0.0]) + w} for e in v] for w, v in E.items()})
    assert a.kinds == Icu.kinds and a.onesided == Icu.onesided and a.floor == {"timing": 0.05, "inside": 0.05, "quality": 0.05}
    assert c.kinds == Icu.kinds + ("copy",) and c.onesided == Icu.onesided + ("copy",) and c.floor["copy"] == 0.05
    ea, ec = a.errors(a.fit(range(6)), a.data[2]), c.errors(c.fit(range(6)), c.data[2])
    assert set(ec) - set(ea) == {"copy"} and all(np.array_equal(ea[k], ec[k], equal_nan=True) for k in ea)   # nothing else moves
    assert ec["copy"].shape == (1, 1, 4) and ec["copy"][0, 0, 1] == 8.9 and np.isnan(ec["copy"][0, 0, 2])
    assert np.array_equal(c.patterns(c.fit(range(6)))["copy"], np.eye(4)[:, :, None]) and "copy" not in a.patterns(a.fit(range(6)))
    assert "c" not in Icu.batch([E[0][0], E[1][0] | {"copy": np.zeros(4)}])                 # an event without copy: none for the batch
    act = c.activity(c.data[0])
    assert act.shape == (1, 1, 4) and np.allclose(act[0, 0], (E[0][0]["ins"][:, 0] - np.median(E[0][0]["calm_in"][:, :, 0], 0))
                                                  / (np.median(np.abs(E[0][0]["calm_in"][:, :, 0] - np.median(E[0][0]["calm_in"][:, :, 0], 0)), 0) + 1e-3))


def test_icu_copies_put_the_stored_faults_back():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
    import icu_copy
    from caf.data import faults
    g = np.random.default_rng(10)
    FS = icu_copy.FS
    t = np.arange(300 * FS) / FS
    X = [np.sin(2 * np.pi * (1.1 + 0.01 * c) * t + 0.3 * np.sin(t / 7)) + 0.05 * g.standard_normal(len(t)) for c in range(3)] + [None]
    X[1][100 * FS:101 * FS] = np.nan
    a, b = 276 * FS, 300 * FS
    f = faults.draw("replay", g, "large", a, b, len(t), FS, win=16 * FS, ramp=16 * FS, min_lag=60 * FS)
    clean, (rep,) = icu_copy.copies(X, [((2,), [f])])
    assert np.isnan(clean[3]) and np.isnan(rep[3]) and (clean[:3] < 1.0).all()
    assert rep[2] == icu_copy.copycheck.CAP and np.allclose(rep[:2], clean[:2])
