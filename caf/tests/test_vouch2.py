"""Known answers for the VOUCH-2 options of round 2 (plan 7.5, 15): window-pooled scales (I2), added evidence (I3), disjoint witnesses (I5),
a price for a second sensor (I6). The defaults are the frozen method; these tests run the new options only."""
import numpy as np
import pytest

from caf import core
from caf.fields.linear import Linear, few, witnesses
from caf.tests.test_core import broken, field, toy

V2 = core.Options(shape="window", combine="fisher", wait=0)


def test_pooled_quantile_gives_every_world_the_same_weight():
    a, b = np.zeros(1000), np.ones(10)                                      # a world with many windows cannot drown a world with few
    assert core.pooled_quantile([a, b], 0.49) == 0.0 and core.pooled_quantile([a, b], 0.51) == 1.0
    assert np.isnan(core.pooled_quantile([np.array([np.nan])], .5))


def test_evidence_is_zero_for_no_score_and_grows_past_the_healthy_range():
    g = np.random.default_rng(0)
    cal = core.healthy_tail([np.r_[np.zeros(500), g.exponential(1.0, 100)], np.r_[np.zeros(300), g.exponential(1.0, 50)]])
    p = core.Part("x", 1, np.ones(1), np.ones(1, bool), [], cal=[cal])
    e = p.evidence(np.array([[0.0], [0.5], [1.0], [5.0], [50.0], [500.0]]))[:, 0]
    assert e[0] == 0.0 and (np.diff(e) > 0).all() and e[-1] > 100            # monotone, and no ceiling far outside the healthy range


def test_vouch2_names_one_and_two_sensors_and_keeps_quiet_on_shared_change():
    g = np.random.default_rng(0)
    data = toy(g, 12)
    fd = field({w: data[w] for w in range(11)})
    v = core.Vouch(fd, range(11), core.Options(shape="window", combine="fisher", smax=2, wait=0, price=True))
    for use in ("one", "all"):
        i, nm = core.first_blame(v.score(broken(data[11], 2, 6.0), use), v.cut(.2, use), np.zeros(4, int), 12)
        assert (i >= 0).all() and nm[:, 2].all() and nm.sum() == 4
    hit = (v.score(broken(broken(data[11], 0, 8.0), 3, -9.0), "one") > v.limit(.2)).any(1)
    assert hit[:, [0, 3]].all(1).mean() >= .75 and not hit[:, [1, 2, 4]].any()
    d = data[11]
    for m, s in ((0, 9.), (1, -9.), (2, 9.), (3, 9.), (4, -9.)):            # everybody moves: nobody explains it
        d = broken(d, m, s)
    assert not (v.score(d, "all") > v.cut(.2, "all")).any()


def test_vouch2_keeps_the_exact_promise_in_new_worlds():
    """The limit still comes from left-out worlds only, so T1 holds whatever shape the score has."""
    g, bad = np.random.default_rng(2), []
    for _ in range(60):
        data = toy(g, 10, runs=2, T=6, tau=.3)
        v = core.Vouch(field({w: data[w] for w in range(9)}), range(9), V2)
        bad.append((v.score(data[9], "all").max((1, 2)) > v.cut(.2, "all")).mean())
    assert np.mean(bad) <= .2 + 2 * np.std(bad) / 60 ** .5


def test_price_stops_a_pair_that_explains_no_more_than_one_sensor():
    """One broken sensor: without a price the recheck may add a healthy partner; with it, a pair must beat the single by a healthy margin."""
    g = np.random.default_rng(4)
    data = toy(g, 12)
    fd = field({w: data[w] for w in range(11)})
    o = dict(shape="window", smax=2, wait=0, clear=.5, recheck=True)
    free, paid = (core.Vouch(fd, range(11), core.Options(**o, price=p)) for p in (False, True))
    d = broken(data[11], 1, 7.0)
    wrong = [((v.score(d, "one") > v.limit(.2))[..., [0, 2, 3, 4]]).mean() for v in (free, paid)]
    assert wrong[1] <= wrong[0]
    assert all(p.drop > 0 for p in paid.one.parts)


def test_witnesses_use_disjoint_partner_sensors():
    g = np.random.default_rng(5)
    M, k = 6, 2                                                             # 6 sensors, 2 inputs each, all driven by one signal
    u = g.normal(size=(5000, 1))
    x = np.repeat(u, M * k, 1) * (1 + .1 * g.normal(size=M * k)) + .3 * g.normal(size=(5000, M * k))
    A = np.c_[x, np.ones(len(x))]
    G = A.T @ A / len(A)
    cols = np.arange(M * k).reshape(M, k)
    target = cols[:, 0]
    ban = np.zeros((M, M * k), bool)
    for m in range(M):
        ban[m, cols[m]] = True
    one = few(G, target, ban, 2)
    D = witnesses(G, target, ban, 2, 3, np.repeat(np.arange(M), k))
    assert np.allclose(D[:M], one)                                          # the first relation is the frozen one
    owner = np.repeat(np.arange(M), k)
    for m in range(M):
        rows = [r for r in range(len(D)) if D[r, target[m]] == 1.0]
        used = [set(owner[np.flatnonzero(D[r, :-1])]) - {m} for r in rows]
        assert len(rows) >= 2 and all(not (a & b) for i, a in enumerate(used) for b in used[i + 1:])


def test_three_witnesses_still_name_the_broken_sensor():
    g = np.random.default_rng(6)
    data = toy(g, 12, M=8)
    i = np.arange(8)[:, None]
    fd = Linear({w: data[w] for w in range(11)}, 8, [i], [i], npart=2)
    fd.nrel = 3
    v = core.Vouch(fd, range(11), V2)
    assert fd.patterns(v.one.model)["between"].shape[1] > 8                 # more than one relation per sensor
    i_, nm = core.first_blame(v.score(broken(data[11], 5, 6.0), "all"), v.cut(.2, "all"), np.zeros(4, int), 12)
    assert (i_ >= 0).all() and nm[:, 5].all() and nm.sum() == 4


def test_fold_imu_bench_stacks_test_people_and_points_cases_at_their_runs():
    from caf.bench_fresh import fold_imu_bench
    from caf.fields.imu import BLOCK, Imu
    g = np.random.default_rng(7)
    L = 256
    X = {}
    for p in range(1, 7):
        t = np.arange((2 + p % 2) * BLOCK * L) / 100
        a = np.stack([9.81 + 0 * t, np.sin(t), np.cos(t)], 1)[:, None] + .05 * g.standard_normal((len(t), 3, 3)).transpose(0, 2, 1)[:, :, :3]
        w = .1 * g.standard_normal((len(t), 3, 3))
        X[p] = np.concatenate([a, w], -1).astype(float)                    # (T, 3 IMUs, 6)
    B = fold_imu_bench(Imu(X, 100), 3, reps=1)
    tr, te = B.worlds(1)
    assert te == [2, 5] and sorted(tr) == [1, 3, 4, 6]
    b, world = B.clean(1)
    assert b["ok"].shape[0] == len(world) == B.I.runs(2) + B.I.runs(5) and (world[: B.I.runs(2)] == 2).all()
    for c in B.cases(1):
        r = np.asarray(c["run"])
        assert r.max() < len(world) and set(world[r]) <= {2, 5}


def test_evidence_stays_finite_far_outside_the_healthy_range():
    """Found in the first development sweep: exp() of a large excess underflowed to 0, so the evidence was infinite (log of 0)."""
    import warnings
    cal = core.healthy_tail([np.r_[np.zeros(50), np.linspace(0, 1, 50)]])
    p = core.Part("x", 1, np.ones(1), np.ones(1, bool), [], cal=[cal])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = p.evidence(np.array([[1e3], [1e6]]))[:, 0]
    assert np.isfinite(e).all() and e[1] > e[0]


def test_witnesses_give_the_same_relations_for_every_set_of_worlds():
    """Found in the first I5 sweep: a later relation without a partner was dropped, so fits on different worlds had different numbers of
    relations and the left-out errors could not be stacked. Now always nrel rows per target."""
    g = np.random.default_rng(8)
    data = toy(g, 6, M=3)
    i = np.arange(3)[:, None]
    fd = Linear(data, 3, [i], [i], npart=2)
    fd.nrel = 3
    shapes = {fd.fit(W)[0][0].shape for W in ([0, 1, 2], [3, 4, 5], [0, 5])}
    assert shapes == {(9, 4)}
    v = core.Vouch(fd, range(6), V2)
    assert np.isfinite(v.limit(.2))


# ---------------------------------------------------------------------------------------------- round 3 (plan 5.11)
def _parts(kinds, M=2):
    g = np.random.default_rng(9)
    cal = core.healthy_tail([g.exponential(1.0, 400)])
    return [core.Part(k, 1, np.ones(1), np.ones(M, bool), [], cal=[cal] * M) for k in kinds]


def test_kind_combination_takes_the_largest_window_and_adds_kinds():
    ps = _parts(["a", "a", "b"])
    raws = [np.array([[1.0, 0.0]]), np.array([[3.0, 0.0]]), np.array([[2.0, 5.0]])]
    e = [p.evidence(r) for p, r in zip(ps, raws)]
    got = core.combine(ps, raws, core.Options(combine="kind"))
    assert np.allclose(got, np.maximum(e[0], e[1]) + e[2])
    fisher = core.combine(ps, raws, core.Options(combine="fisher"))
    assert np.allclose(fisher, e[0] + e[1] + e[2]) and (got <= fisher + 1e-12).all()


def test_harmonic_mean_combination_is_zero_without_evidence_and_near_the_largest():
    ps = _parts(["a", "b", "c"])
    zero = [np.zeros((1, 2))] * 3
    assert np.allclose(core.combine(ps, zero, core.Options(combine="hmp")), 0.0)
    raws = [np.array([[50.0, 0.0]]), np.zeros((1, 2)), np.zeros((1, 2))]
    e = ps[0].evidence(raws[0])[0, 0]
    h = core.combine(ps, raws, core.Options(combine="hmp"))[0, 0]
    assert e - np.log(3) - 1e-9 <= h <= e                                  # a soft maximum: one strong part, divided by the number of parts


def test_reliability_lowers_a_part_whose_healthy_tail_does_not_carry_over():
    g = np.random.default_rng(10)
    stable = [g.exponential(1.0, 500) for _ in range(10)]
    shifting = [g.exponential(1.0 + 3.0 * (i % 3 == 0), 500) for i in range(10)]          # every third world is far noisier
    assert core.reliability(stable) > 0.95                                  # up to sampling
    assert core.reliability(shifting) < 0.5


def test_cusum_adds_up_a_small_persistent_score_and_forgets_single_spikes():
    B = np.zeros((2, 10, 1))
    B[0, 3:, 0] = 1.5                                                       # small, lasting
    B[1, 4, 0] = 3.0                                                        # one spike
    S = core.cusum(B, 1.0)
    assert np.allclose(S[0, :, 0], np.r_[0, 0, 0, 0.5 * np.arange(1, 8)])
    assert S[1, 4, 0] == 2.0 and S[1, -1, 0] == 0.0


@pytest.mark.parametrize("extra", [dict(combine="kind"), dict(combine="hmp"), dict(reliab=True), dict(cusum=True)])
def test_round3_options_keep_the_promise_and_name_the_broken_sensor(extra):
    from dataclasses import replace
    g, bad = np.random.default_rng(11), []
    opt = replace(V2, windows=(1, 2), **extra)
    for _ in range(40):
        data = toy(g, 10, runs=2, T=8, tau=.3)
        v = core.Vouch(field({w: data[w] for w in range(9)}), range(9), opt)
        bad.append((v.score(data[9], "all").max((1, 2)) > v.cut(.2, "all")).mean())
    assert np.mean(bad) <= .2 + 2 * np.std(bad) / 40 ** .5
    data = toy(np.random.default_rng(0), 12)
    v = core.Vouch(field({w: data[w] for w in range(11)}), range(11), opt)
    i, nm = core.first_blame(v.score(broken(data[11], 2, 6.0), "all"), v.cut(.2, "all"), np.zeros(4, int), 12)
    assert (i >= 0).all() and nm[:, 2].all() and nm.sum() == 4
