"""E7 (plan 10) on made-up data only: the rules that find real changes and the sensors they move, and the scorer's reading at equal false
blame."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

import e7  # noqa: E402
import e7_test  # noqa: E402


def test_window_labels_need_a_clear_majority():
    y = np.r_[np.full(8, 2), np.full(2, 3), np.full(6, 3), np.full(4, -1), np.full(10, 4)]     # windows of 10 samples
    assert list(e7.window_labels(y, 10, 3)) == [2, -1, 4]                  # 8 of 10 is enough, 6 of 10 is not


def test_changes_need_long_stretches_a_short_gap_and_one_run():
    b, A, B, C = 48, 1, 2, 3
    run0 = [A] * 20 + [-1] * 3 + [B] * 25                                  # one change, start 20, B from 23
    run1 = [A] * 10 + [-1] * 9 + [B] * 29                                  # gap 9: no change
    run2 = [A] * 7 + [B] * 41                                              # A too short: no change
    run3 = [A] * 40 + [C] * 8                                              # one change at 40 (B fits exactly)
    lab = np.array(run0 + run1 + run2 + run3)
    assert e7.imu_changes(lab, b) == [(0, 20, 23, A, B), (3, 40, 40, A, C)]
    assert e7.imu_changes(np.array([A] * 44 + [B] * 52), b) == []          # B has 4 windows in run 0, the rest in run 1: not one run


def test_shift_needs_four_judged_windows():
    f = np.zeros((16, 5))
    f[8:, 2] = 3.0
    ok = np.ones(16, bool)
    assert e7.shift((f, None, ok), 0, 8, np.ones(5)) == 3.0
    ok[:5] = False                                                          # 3 judged windows left in the first block
    assert e7.shift((f, None, ok), 0, 8, np.ones(5)) is None


def toy_imu(seed=0):
    """Three IMUs, two people, two runs of 48 windows each: activity 1 then 2 in run 0, at window 24; only IMU 1 changes its numbers."""
    g = np.random.default_rng(seed)
    F = {}
    for p in (1, 2):
        F[p] = []
        for m in range(3):
            f = g.normal(0, 1, (96, 5))
            if m == 1:
                f[24:48] += 6.0
            F[p].append((f, None, np.ones(96, bool)))
    lab = np.r_[np.full(24, 1), np.full(24, 2), np.full(48, 1)]
    return SimpleNamespace(M=3, F=F), {1: lab, 2: lab}


def test_imu_rule_finds_the_one_imu_that_moves():
    I, labs = toy_imu()
    sp, tau = e7.imu_rule(I, labs, 48)
    assert sp.shape == (3, 5) and tau.shape == (3,)
    (r, s, b0, A, B), = e7.imu_changes(labs[1], 48)
    d = np.array([e7.shift(I.F[1][m], r * 48 + s - 8, r * 48 + b0, sp[m]) for m in range(3)])
    assert list(d > tau) == [False, True, False]


def test_plant_rule_finds_the_one_sensor_that_moves():
    g, H, J = np.random.default_rng(1), 20, 4
    pre = g.normal(0, 1, (3, 5, 24 * H, J + 2))                             # two input signals after the J sensors
    mu, sp, tau = e7.plant_rule(pre, J, H)
    assert mu.shape == sp.shape == tau.shape == (J,)
    post = g.normal(0, 1, (24 * H, J + 2))
    post[3 * H:, 2] += 5.0                                                  # sensor 2 moves from hour 3
    m = post[:, :J].reshape(-1, H, J).mean(1)
    d = (np.abs(m[1:9] - mu) / sp).max(0)
    assert list(d > tau) == [False, False, True, False]


def test_icu_stat_and_rule():
    calm = np.zeros((7, 7)) + np.arange(7)[:, None] * 0.01                  # a calm stretch that barely moves
    x = calm[0].copy()
    x[3] += 1.0
    assert e7.icu_stat(x, calm) > 10                                        # 1.0 against the floor 0.05
    assert e7.icu_stat(np.full(7, np.nan), calm) is None                    # an absent channel
    g = np.random.default_rng(2)
    E = [dict(calm_in=g.normal(0, 1, (7, 4, 12))) for _ in range(30)]
    tau = e7.icu_rule(E)
    assert tau.shape == (4,) and np.isfinite(tau).all()


def test_at_fb_reads_the_share_where_false_blame_is_the_promise():
    F = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2], [0.4, 0.4]])          # four cuts, two worlds
    H = np.array([[0.0, np.nan], [0.2, np.nan], [0.6, np.nan], [0.8, np.nan]])
    assert np.isclose(e7_test.at_fb(F, H, np.arange(2), 0.15), 0.4)         # half way between 0.2 and 0.6
    assert np.isclose(e7_test.at_fb(F, H, np.array([0, 0]), 0.10), 0.2)
    assert np.isnan(e7_test.at_fb(F, H, np.array([1, 1]), 0.10))           # no drawn world has a change
    F2 = np.array([[0.1, 0.1], [0.1, 0.1]])                                 # two cuts at the same false blame: the fewest blamed
    H2 = np.array([[0.5, 0.5], [0.3, 0.3]])
    assert np.isclose(e7_test.at_fb(F2, H2, np.arange(2), 0.1), 0.3)


def test_jobs():
    assert len(e7.jobs("dsads")) == 8 and len(e7.jobs("realdisp")) == 17 and len(e7.jobs("plant")) == 25
    assert len(e7.jobs("pamap2")) == 8 and len(e7.jobs("vtac")) == 1
    assert [round(e7.q_of(m), 4) for m in (3, 5, 9, 41, 4)] == [0.9833, 0.99, 0.9944, 0.9988, 0.9875]
