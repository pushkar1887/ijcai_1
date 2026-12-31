"""E7L (plan 10) on made-up data only: Luo's surface labels and its bench read once (a made-up luo.person; no file of Luo is opened), and the
rig's cycle numbers, valve labels and changes (a made-up profile in place of the rig's labels, as caf/tests/test_e6l.py)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

from caf.data import hydraulic  # noqa: E402
import e1r  # noqa: E402
import e7l  # noqa: E402


def test_surface_labels():
    y = e7l.surface_labels(dict(trial_starts=[0, 10, 20, 30, 40], trials=[1, 4, 10, 16, 17]), 50)
    assert list(y) == [-1] * 10 + [0] * 10 + [1] * 10 + [2] * 10 + [3] * 10     # calibration, flat even, cobblestone, upstairs, downstairs


def fake_luo(monkeypatch, n=4):
    """n made-up people: 13 trials of 4 windows (calibration 1, flat ground 4 to 9, cobblestone 10 to 15); IMU 2 moves on cobblestone."""
    from caf.data import luo
    g, calls = np.random.default_rng(5), []

    def person(p, L=256):
        calls.append(p)
        trials = [1] + list(range(4, 16))
        x = g.normal(0, .3, (len(trials) * 4 * L, 6, 6))
        x[:, :, 2] += 9.81
        x[7 * 4 * L:, 2, :3] += 3.0                                         # trials 10 to 15: IMU 2's acceleration
        return x, dict(trial_starts=[i * 4 * L for i in range(len(trials))], trials=trials)

    monkeypatch.setattr(luo, "person", person)
    monkeypatch.setitem(luo.LUO, "people", list(range(1, n + 1)))
    monkeypatch.setattr(e1r, "_B", {})
    monkeypatch.setattr(e7l, "_LUO", {})
    return calls


def test_luo_bench_reads_each_person_once_and_labels_every_sample(monkeypatch):
    calls = fake_luo(monkeypatch)
    B, ys = e7l.luo_bench()
    assert sorted(calls) == [1, 2, 3, 4] and B.I.copy                      # e1r2.get's bench: the copy numbers on
    for p in (1, 2, 3, 4):
        y = ys[p]
        assert len(y) == len(B.I.X[p]) and (y[:4 * 256] == -1).all() and (y[4 * 256:28 * 256] == 0).all() and (y[28 * 256:] == 1).all()
    assert e7l.luo_bench()[0] is B and len(calls) == 4                      # kept for the next fold of the same process


def test_luo_changes_follow_e7s_rule(monkeypatch):
    fake_luo(monkeypatch)
    B, ys = e7l.luo_bench()
    C, tau = e7l.changes(B, 0, "luo", ys)
    assert tau.shape == (6,) and len(C) == 1                                # fold 0 tests person 1: flat ground meets cobblestone in run 0
    c = C[0]
    assert c["run"] == 0 and c["start"] == 28 and c["change"] == (1, 0, 1) and c["moved"][2]


def fake_rig(monkeypatch, signals=None):
    """As caf/tests/test_e6l.py: 36 worlds (cooler, accumulator, pump), one block of 41 or 50 cycles each, the valve stepping every 10 cycles."""
    from caf import bench_hyd
    rows = []
    for w, (c, a, p) in enumerate((c, a, p) for c in (3, 20, 100) for a in (90, 100, 115, 130) for p in (0, 1, 2)):
        rows += [[c, (100, 90, 80, 73)[(x // 10) % 4], p, a, 0] for x in range(41 + 9 * (w % 2))]
    prof = np.array(rows, int)
    monkeypatch.setattr(hydraulic, "profile", lambda path=None: (prof, hydraulic.PROFILE))
    X = np.random.default_rng(3).standard_normal((len(prof), 60, 14)) * 3 + 5 if signals is None else signals(prof)
    return bench_hyd.HydBench(signals=X), prof


def test_rig_finds_the_valve_steps_and_the_one_sensor_that_moves(monkeypatch):
    def signals(prof):                                                      # every sensor constant but sensor 5, which follows the valve
        x = np.full((len(prof), 60, 14), 5.0)
        x[:, :, 5] += 10.0 * np.array([(100, 90, 80, 73).index(v) for v in prof[:, 1]])[:, None]
        return x

    B, prof = fake_rig(monkeypatch, signals)
    F, ok, lab, T1 = e7l.rig_numbers(B)
    assert T1 == 49 and F.shape == (36 * 49, 14)
    assert list(lab[:40]) == list(prof[1:41, 1]) and (lab[40:49] == -1).all() and ok[:40].all() and not ok[40:49].any()   # run 0: 41 cycles
    assert np.allclose(F[:40, 5], 5.0 + 10.0 * np.array([(100, 90, 80, 73).index(v) for v in prof[1:41, 1]]))
    with np.errstate(divide="ignore", invalid="ignore"):                  # tau is 0 here: nothing else moves at all
        C, tau = e7l.rig_cases(B, 0)
    _, i, _ = B._test_runs(0)
    assert tau.shape == (14,) and len(C) == sum(3 if B.live[x] == 41 else 4 for x in i) > 0
    for c in C:
        r = i[c["run"]]
        a = B.first[r] + c["start"]                                         # window t covers cycle t + 1: a is the last cycle of the old level
        assert list(np.flatnonzero(c["moved"])) == [5] and c["start"] in (9, 19, 29, 39) and c["gap"] == 0
        assert prof[a, 1] != prof[a + 1, 1] and c["change"] == (int(B.world[r]), a + 1, prof[a, 1], prof[a + 1, 1])


def test_e7l_sets_folds_and_tag():
    assert e7l.SETS == ("luo", "hydraulic", "vitaldb") and e7l.FIELD == {"luo": "wearables", "hydraulic": "plant", "vitaldb": "icu"}
    assert [e1r.FOLDS[d] for d in e7l.SETS] == [10, 6, 1] and e7l.TAG == "e7l" and e7l.RIG_BLOCK == 5
