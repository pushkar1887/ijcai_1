"""Known answers for the VOUCH core (plan 5 and 6)."""
import numpy as np
import pytest

from caf import core
from caf.fields.linear import Linear


def toy(g, K, M=5, runs=4, T=12, tau=.1, worlds=None):
    """M sensors see one hidden signal; every world has its own gains. Runs of a world share them."""
    data = {}
    for w in worlds or range(K):
        b = 1 + tau * g.normal(size=M)
        u = g.normal(size=(runs, T, 2))
        x = u[..., :1] * b + u[..., 1:] * np.arange(M) / M + .1 * g.normal(size=(runs, T, M))
        data[w] = dict(A=np.concatenate([x, np.ones((runs, T, 1))], -1)[None], own={}, ok=np.ones((runs, T), bool))
    return data


def field(data, M=5):
    i = np.arange(M)[:, None]
    return Linear(data, M, [i], [i], npart=3)


def broken(d, m, size):
    A = d["A"].copy()
    A[0, ..., m] += size
    return dict(d, A=A)


def test_names_one_and_two_sensors():
    g = np.random.default_rng(0)
    data = toy(g, 12)
    fd = field({w: data[w] for w in range(11)})
    v = core.Vouch(fd, range(11), core.Options(smax=2, wait=0))
    c = v.limit(.2)
    for use in ("one", "all", "plus"):
        S = v.score(broken(data[11], 2, 6.0), use)
        i, nm = core.first_blame(S, v.cut(.2, use), np.zeros(4, int), 12)
        assert (i >= 0).all() and nm[:, 2].all() and nm.sum() == 4
    B = v.score(broken(broken(data[11], 0, 8.0), 3, -9.0), "one")
    hit = (B > c).any(1)
    assert hit[:, [0, 3]].all(1).mean() >= .75 and not hit[:, [1, 2, 4]].any()


def test_gate_keeps_quiet_when_nobody_explains_it():
    g = np.random.default_rng(1)
    data = toy(g, 12, M=8)
    fd = field({w: data[w] for w in range(11)}, 8)
    d = data[11]
    for m, s in ((0, 9.), (2, -9.), (4, 9.), (5, 9.), (7, -9.)):
        d = broken(d, m, s)
    on = core.Vouch(fd, range(11), core.Options(wait=0))
    assert not (on.score(d) > on.limit(.2)).any()


def test_exact_promise_in_new_worlds():
    """Share of healthy runs blamed in new worlds stays under alpha for 'all', and under 2 alpha for 'plus'."""
    g, bad = np.random.default_rng(2), {"all": [], "plus": []}
    for _ in range(60):
        data = toy(g, 10, runs=2, T=6, tau=.3)
        v = core.Vouch(field({w: data[w] for w in range(9)}), range(9), core.Options(wait=0))
        for u, b in bad.items():
            b.append((v.score(data[9], u).max((1, 2)) > v.cut(.2, u)).mean())
    assert np.mean(bad["all"]) <= .2 + 2 * np.std(bad["all"]) / 60 ** .5
    assert np.mean(bad["plus"]) <= .4


def test_too_few_worlds_never_blame():
    data = toy(np.random.default_rng(3), 6)
    v = core.Vouch(field({w: data[w] for w in range(5)}), range(5), core.Options(wait=0))
    assert v.limit(.1) == np.inf
    assert not (v.score(broken(data[5], 1, 50.), "plus") > v.cut(.1, "plus")).any()


def test_hold_and_first_blame():
    S = np.zeros((1, 6, 2))
    S[0, 2:5, 1] = 3.0
    assert core.hold(S, 2)[0, :, 1].tolist() == [0, 0, 0, 0, 3, 0]
    i, nm = core.first_blame(S, 1.0, np.array([3]), 3)
    assert i[0] == 3 and nm[0].tolist() == [False, True]
    assert core.first_blame(S, 1.0, np.array([5]), 1)[0][0] == -1


def test_trust_falls_fast_returns_slowly_and_is_monotone():
    B = np.zeros((1, 40, 2))
    B[0, 5:10, 0] = 9.0
    r = core.trust(B, 1.0)
    assert r[0, 4, 0] == 1 and r[0, 6, 0] < .1 and .3 < r[0, 25, 0] < .9 and (r[0, :, 1] == 1).all()
    g = np.random.default_rng(4)
    X = np.abs(g.standard_t(3, size=(3, 50, 4)))
    L = [core.trust_lost(X, c) for c in np.geomspace(.1, 50, 40)]
    assert (np.diff(L) <= 1e-12).all()


def test_trust_limit_keeps_its_promise():
    g, pool = np.random.default_rng(5), []
    for _ in range(150):
        pool.append(np.exp(.8 * g.normal()) * np.abs(g.standard_t(4, size=(3, 30, 3))))
    lost = []
    for _ in range(80):
        i = g.choice(150, 18, replace=False)
        lost.append(core.trust_lost(pool[i[-1]], core.trust_limit([pool[j] for j in i[:-1]], .1)))
    assert np.mean(lost) <= .1 + 2 * np.std(lost) / 80 ** .5


@pytest.mark.parametrize("n", [1, 4])
def test_smooth(n):
    r = np.arange(12.).reshape(1, 12, 1)
    s = core.smooth(r, n)
    assert np.isnan(s[0, :n - 1]).all() and np.allclose(s[0, n - 1:, 0], [np.mean(range(t - n + 1, t + 1)) for t in range(n - 1, 12)])


def test_a_world_without_usable_windows_fails_loudly():
    """An empty world used to give NaN second moments and so a NaN fit for every set of worlds that held it (E1, plant mode 4)."""
    data = toy(np.random.default_rng(1), 3)
    data[2]["ok"][:] = False
    with pytest.raises(ValueError, match="world 2"):
        field(data)


def test_joint_metric_is_the_mahalanobis_remove_and_retest():
    """In the joint kind, the leftover of sensor m equals the Mahalanobis length of the other sensors' readings."""
    g = np.random.default_rng(6)
    data = toy(g, 9)
    i = np.arange(5)[:, None]
    fd = Linear(data, 5, [i], [i], npart=3, kinds=("joint",))
    mod = fd.fit(range(9))
    q = fd.errors(mod, data[0])["joint"].reshape(-1, 5)
    S = fd.patterns(mod)["joint"]
    e = core.leftovers(q, core.basis(S), 5)
    mu, sd, W = mod[2]
    C = np.linalg.inv(W @ W)                                                # the (ridged) covariance behind the metric
    x = (data[0]["A"][0].reshape(-1, 6)[:, :5] - mu) / sd
    for m in range(5):
        r = [k for k in range(5) if k != m]
        assert np.allclose(e[:, m] ** 2, np.einsum("ni,ij,nj->n", x[:, r], np.linalg.inv(C[np.ix_(r, r)]), x[:, r]))


def test_icu_checks_see_an_offset_that_started_before_the_window():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
    import icu_cases as c
    g = np.random.default_rng(7)
    t = np.arange(300 * c.FS) / c.FS
    x = np.sin(2 * np.pi * 1.2 * t) + 0.05 * g.standard_normal(len(t))
    y = x.copy()
    y[276 * c.FS:] += 5 * x.std()
    a, b = (c.checks(c.s.channel(v, 3, 240.0), (284.0, 300.0), 3) for v in (x, y))
    assert abs(a[5]) < 0.2 and 4.5 < b[5] < 5.5                             # level
    assert np.abs(a[[0, 1, 3, 4]] - b[[0, 1, 3, 4]]).max() < 0.2            # the old checks do not move


def test_an_icu_channel_without_a_calm_reference_gets_no_fault():
    """A fault is sized on the patient's own calm stretch; a channel whose calm stretch is missing or flat has no size, so it gets no fault
    (found on VTaC after the freeze: size NaN or about 0), and put stops instead of returning NaN."""
    import sys
    from pathlib import Path
    import pytest
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
    import icu_cases as c
    from caf.data import faults
    t = np.arange(300 * c.FS) / c.FS
    ok, gone, flat = np.sin(2 * np.pi * 1.2 * t), np.sin(2 * np.pi * 1.2 * t), np.zeros(len(t))
    gone[: 210 * c.FS] = np.nan                                             # data only after the calm stretch
    flat[250 * c.FS:] = np.sin(2 * np.pi * 1.2 * t[250 * c.FS:])            # flat in the calm stretch, alive later
    assert c.sized(ok) and not c.sized(gone) and not c.sized(flat)
    f = faults.draw("bias", np.random.default_rng(0), "large", 276 * c.FS, 300 * c.FS, len(t), c.FS, win=16 * c.FS, ramp=16 * c.FS, min_lag=60 * c.FS)
    assert np.isfinite(c.put(ok, 3, f)).all()
    for x in (gone, flat):
        with pytest.raises(ValueError, match="no calm stretch"):
            c.put(x, 3, f)


def test_clear_gate_names_a_big_fault_during_a_real_change_but_not_a_shared_change():
    """Four sensors with one own check each. Others disturbed at 3, the fault at 30: the strict gate stays shut, the clear gate names it.
    Three sensors moving together at 30 stay unnamed under both."""
    S = np.eye(4)[:, :, None]
    p = core.Part("inside", 1, np.ones(4), np.ones(4, bool), [(np.arange(4)[:, None], core.basis(S))], tau=1.0)
    fault, shared = np.array([[30.0, 3, 3, 0]]), np.array([[30.0, 28, 26, 0]])
    strict, clear = core.Options(contrast=False), core.Options(contrast=False, clear=0.5)
    assert p.raw(fault, strict)[0].max() == 0 and p.raw(fault, clear)[0].argmax() == 0 and p.raw(fault, clear)[0].max() > 3
    assert p.raw(shared, strict)[0].max() == 0 and p.raw(shared, clear)[0].max() == 0


def test_recheck_names_a_second_fault_that_a_strong_one_hides():
    """Two sensors with their own inside checks: a large fault on 0 and a medium one on 1. Without recheck the clear gate stops at sensor 0."""
    import numpy as np
    from caf import core
    U = np.zeros((3, 6, 2))
    for m in range(3):
        U[m, 2 * m:2 * m + 2] = np.eye(2)
    sets = [(np.arange(3)[:, None], core.basis(U)), (np.array([[0, 1], [0, 2], [1, 2]]), core.basis(np.concatenate([U[[0, 0, 1]], U[[1, 2, 2]]], -1)))]
    q = np.array([[20.0, 0, 6.0, 0, 0.3, 0]])
    p = core.Part("t", 1, np.ones(6), np.ones(3, bool), sets, tau=1.0)
    plain = p.raw(q, core.Options(contrast=False, clear=0.5, smax=2))[0][0]
    again = p.raw(q, core.Options(contrast=False, clear=0.5, smax=2, recheck=True))[0][0]
    assert plain[0] > 0 and plain[1] == 0 and plain[2] == 0
    assert again[0] >= plain[0] and again[1] > 0 and again[2] == 0               # the pair can also raise the first sensor's score
    q2 = np.array([[20.0, 0, 0.5, 0, 0.3, 0]])                              # the rest is healthy noise: nothing more is named
    assert (p.raw(q2, core.Options(contrast=False, clear=0.5, smax=2, recheck=True))[0][0][1:] == 0).all()


def test_imu_batch_skips_windows_with_a_missing_imu_everywhere():
    """Made-up IMUs: a gap in IMU 1 makes that window unusable in learning AND in new runs; fault sizes come from the given people only."""
    from caf.fields import imu
    g = np.random.default_rng(3)
    T = imu.BLOCK * 256 * 2
    X = {p: np.concatenate([g.normal(0, 1, (T, 3, 3)) + [0, 0, 9.81], g.normal(0, .3, (T, 3, 3))], -1).astype(np.float32) for p in (1, 2, 3)}
    X[2][:, 1] *= 4
    X[1][300:500, 1] = np.nan
    I = imu.Imu(X, 100)
    b = I.batch(1)
    assert b["A"].shape == (1, 2, imu.BLOCK, 3 * imu.NF + 1) and b["ok"].shape == (2, imu.BLOCK)
    assert not b["ok"][0, 1] and b["ok"][0, 3:].all() and (b["A"][0, 0, 1] == 0).all()
    fd = I.field([1, 3])
    assert (fd.data[1]["ok"] == b["ok"]).all()
    I.reference([1, 3])
    sd13 = I.sd.copy()
    I.reference([1, 2, 3])
    assert sd13[1, 0] < I.sd[1, 0]


def test_a_feature_that_never_moved_gets_its_resolution_as_sd():
    """Found after E1 (DSADS): a share-of-samples check that was 0 in every training window got SD 1e-9, so one healthy sample at the device's
    range gave a joint error of about 1e8 and set the limit. Now the SD is at least the feature's resolution, and nothing else changes."""
    from caf.fields.linear import floored
    sd = np.array([0.0, 2.0, 3.0, 0.0, 1e-12, 4.0])
    types = np.array([0, 1, 1, 2, 2, 2])
    res = np.array([0.5, 0, 0, 0, 0, 0])
    out = floored(sd, types, res)
    assert out[0] == 0.5 and out[1] == 2.0 and out[2] == 3.0 and out[5] == 4.0       # resolution; a feature that moves keeps its SD
    assert np.allclose(out[3:5], 1e-3 * np.median([1e-12, 4.0]))                     # else 1e-3 of the median positive SD of its type
    assert floored(np.zeros(3), np.zeros(3, int))[0] == 1.0                          # nothing moves anywhere: unit SD, never 1e-9


def test_one_rail_sample_in_a_new_world_is_not_a_million_sds():
    """Joint relation and pooled baselines on a field whose inside check never moved in training."""
    from caf.baselines import classic
    g = np.random.default_rng(3)
    data = toy(g, 6)
    for d in data.values():                                                 # one inside check per sensor, 0 in every training window
        d["own"] = {"inside": np.zeros(d["ok"].shape + (5, 1))}
    i = np.arange(5)[:, None]
    fd = Linear(data, 5, [i], [i], npart=3, kinds=("between", "inside", "joint"), floor={"inside": 0.02}, center=True)
    fd.res = {"inside": np.array([10 / 64])}                                # a share times 10 over 64 samples
    mod = fd.fit(range(6))
    assert np.allclose(mod[2][1][5:], 10 / 64)
    new = toy(g, 1, worlds=[9])[9]
    new["own"] = {"inside": np.zeros(new["ok"].shape + (5, 1))}
    new["own"]["inside"][0, 3, 2] = 10 / 64                                 # one sample at the range on sensor 2
    j = fd.errors(mod, new)["joint"]
    assert np.isfinite(j).all() and np.abs(j).max() < 50
    mu, sd, Z, w = classic.pooled(fd, range(6))
    assert sd.min() >= 1e-3 and np.allclose(sd[5:], 10 / 64)
    b4 = classic.Reconstruct("reg")
    m = b4.fit(fd, range(6))
    assert np.abs(b4.score(fd, m, new)).max() < 50


def test_icu_level_is_missing_when_the_calm_stretch_is_gaps():
    """Found after E1 (VTaC): a calm stretch of gaps is filled with the median, so it is flat; its SD 1e-9 gave levels up to 8e10.
    Now level and peak are missing there, by the same 20% rule as the other inside numbers; a sound channel is unchanged."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))
    import icu_cases as c
    g = np.random.default_rng(8)
    t = np.arange(300 * c.FS) / c.FS
    x = np.sin(2 * np.pi * 1.2 * t) + 0.05 * g.standard_normal(len(t))
    gap = x.copy()
    gap[25 * c.FS: 205 * c.FS] = np.nan                                     # the whole calm stretch (30 to 200 s) is missing
    half = x.copy()
    half[30 * c.FS: 120 * c.FS] = np.nan                                    # half of it is missing
    a, b, h = (c.checks(c.s.channel(v, 3, 240.0), (284.0, 300.0), 3) for v in (x, gap, half))
    assert np.isfinite(a[5:7]).all() and abs(a[5]) < 0.2
    assert np.isnan(b[5:7]).all() and np.isnan(h[5:7]).all()
    assert np.allclose(a[:5], b[:5], equal_nan=True)                        # the five old numbers do not change
