import numpy as np

from caf import vouch


def line(*cols):
    return vouch.unit(np.array(cols, float)[:, :, None])


def test_one_sensor_explains_and_is_named():
    U = line([1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1])
    s = vouch.scores(5 * np.array([1.0, 1, 0, 0]), U)
    assert s.argmax() == 0 and s[0] > 3 and (s[1:] < 1).all()


def test_shared_change_and_twins_are_not_blamed():
    U = line([1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1])
    assert vouch.scores(50 * np.array([1.0, -1, 1, -1]), U).max() < 1.01          # nobody explains it
    assert vouch.scores(50 * np.array([1.0, 1, 0, 0]), line([1, 1, 0, 0], [2, 2, 0, 0])).max() < 1e-3   # two explain it
    assert vouch.scores(np.zeros(4), U).max() == 0


def test_distance_matches_least_squares():
    g = np.random.default_rng(0)
    A = g.normal(size=(5, 7, 2)); Q = np.stack([np.linalg.qr(a)[0] for a in A]); q = g.normal(size=(4, 7))
    d = vouch.distances(q, Q)
    for i in range(4):
        for m in range(5):
            b = np.linalg.lstsq(A[m], q[i], rcond=None)[0]
            assert abs(d[i, m] - np.linalg.norm(q[i] - A[m] @ b)) < 1e-9


def test_hold_needs_the_whole_stretch():
    s = np.array([[1.0], [5], [4], [0], [6], [7]])
    assert vouch.hold(s, 1)[:, 0].tolist() == [-np.inf, 1, 4, 0, 0, 6]


def test_limit_one_run_per_world_is_split_conformal():
    v = np.arange(1.0, 20)                                                          # K = 19
    assert vouch.limit([[x] for x in v], 0.05) == 19 and vouch.limit([[x] for x in v], 0.10) == 18
    assert vouch.limit([[x] for x in v], 0.04) == np.inf


def test_limit_keeps_its_promise_on_a_new_world():
    g = np.random.default_rng(1); bad = []
    for _ in range(4000):
        mu = g.exponential(2.0, 18)                                                 # very different worlds
        w = [m + g.normal(size=7) for m in mu]
        bad.append(w[-1][0] > vouch.limit(w[:-1], 0.15))
    assert 0.09 < np.mean(bad) <= 0.15 + 3 * np.sqrt(0.15 * 0.85 / 4000)
