"""The round-4 diagnosis (caf/diag.py) must not change VOUCH: same scores as core.Vouch, same outcomes as bench.outcome."""
import numpy as np

from caf import bench, core, diag
from caf.tests.test_core import broken, field, toy

V2 = core.Options(shape="window", combine="fisher", wait=1, smax=2)


def _setup(split=False):
    g = np.random.default_rng(3)
    data = toy(g, 12)
    fd = field({w: data[w] for w in range(11)})
    v = core.Vouch.__new__(core.Vouch)
    v._pair = {}                                                            # core.Vouch's split is only used where fits need no refit (ICU)
    v.__init__(fd, range(11), V2, split=split)
    return data, fd, v, diag.Diag(fd, range(11), V2, split=split)


def test_diag_gives_vouch_scores_bit_for_bit():
    data, fd, v, d = _setup()
    b = broken(data[11], 2, 4.0)
    r = diag.rules(d, b, 3)
    for use in ("all", "plus", "one"):
        assert np.array_equal(r[use], v.score(b, use))
    assert all(np.array_equal(a, b) for a, b in zip(d.peaks, v.peaks))
    S, A, point, gate, why = diag.look(d.one, b, np.full(len(b["A"][0]), 2))
    assert np.array_equal(S, v.score(b, "one")) and np.array_equal(diag.look(d.one, b)[0], S)


def test_split_diag_gives_split_vouch_scores():
    data, fd, v, d = _setup(split=True)
    b = broken(data[11], 1, 4.0)
    assert np.array_equal(d.one.score(b), v.score(b, "one")) and np.isclose(d.limit(.2), v.limit(.2))


def test_vectorised_outcomes_equal_bench_outcome():
    g = np.random.default_rng(0)
    for _ in range(20):
        N, T, M, H = 30, 15, 4, 6
        S = g.exponential(1, (N, T, M)) * (g.random((N, T, M)) < .5)
        br = np.zeros((N, M), bool)
        br[np.arange(N), g.integers(0, M, N)] = True
        br[:5, 0] = True
        st = g.integers(0, T - 2, N)
        cuts = np.sort(g.exponential(1.5, 9))
        code, delay = diag.outcomes(S, cuts, br, st, H)
        for j, c in enumerate(cuts):
            a, i = bench.outcome(S, c, br, st, H)
            assert np.array_equal(code[j], a) and np.array_equal(delay[j], np.where(i >= 0, i - st, -1))


def test_evidence_of_one_column_is_that_of_the_parts():
    g = np.random.default_rng(1)
    cal = core.healthy_tail([g.exponential(1, 300), g.exponential(1.2, 200)])
    x = np.r_[0.0, g.exponential(2, 50), 40.0]
    p = core.Part("x", 1, np.ones(1), np.ones(1, bool), [], cal=[cal])
    assert np.array_equal(diag.ev1(cal, x), p.evidence(x[:, None])[:, 0])


def test_peak_rule_blames_only_when_every_fit_peak_passes():
    data, fd, v, d = _setup()
    c = d.limit(.2)
    for w in (11,):
        r = diag.rules(d, data[w], 4)
        assert (r["peak"] >= r["all"]).all() and (r["med"] >= r["all"]).all() and (r["but1"] >= r["all"]).all()
        every = np.min([f.score(data[w]).max((1, 2)) for f in d.fits], 0)                # T1's event: every fit's peak above c
        assert ((r["peak"].max((1, 2)) > c) <= (every > c)).all()


def test_look_points_at_the_broken_sensor_and_the_alarm_rises():
    data, fd, v, d = _setup()
    b = broken(data[11], 3, 6.0)
    N = len(b["A"][0])
    S, A, point, gate, why = diag.look(d.one, b, np.full(N, 3))
    _, A0 = diag.look(d.one, data[11])
    assert point[:, 2:].mean() > .9 and gate[:, 2:].mean() > .9 and (why[:, 2:] == 0).mean() > .9
    assert A[:, 2:].min() > A0.max()
    assert not diag.look(d.one, b, np.full(N, -1))[2].any()                 # no broken sensor: nothing to point at
