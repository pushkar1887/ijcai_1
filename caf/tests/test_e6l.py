"""E6L (plan 10) on made-up data only: the fold's test people stacked as E1R's Luo bench, and the rig's faults from E1R's start cycle to the
run's end (a made-up profile in place of the rig's labels; no file of the rig or of Luo is opened)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

from caf import bench  # noqa: E402
from caf.data import hydraulic  # noqa: E402
import e1r  # noqa: E402
import e6  # noqa: E402
import e6l  # noqa: E402


def toy_people(g, n=6):
    from caf.fields.imu import BLOCK
    X = {}
    for p in range(1, n + 1):
        t = np.arange((2 + p % 2) * BLOCK * 256) / 100
        a = np.stack([9.81 + 0 * t, np.sin(t), np.cos(t)], 1)[:, None] + .05 * g.standard_normal((len(t), 3, 3))
        X[p] = np.concatenate([a, .1 * g.standard_normal((len(t), 3, 3))], -1)   # (T, 3 IMUs, 6)
    return X


def test_tested_one_person_and_a_fold_of_three():
    from caf.bench_fresh import fold_imu_bench
    from caf.fields.imu import Imu
    X = toy_people(np.random.default_rng(1))
    one = bench.ImuBench(Imu(X, 100), reps=1)
    assert e6.tested(one, 2) == [(3, 0)]
    B = fold_imu_bench(Imu(X, 100), 3, reps=1)
    assert e6.tested(B, 1) == [(2, 0), (5, B.I.runs(2))]


def test_imu_cases_point_into_the_stack_of_the_test_people():
    from caf.bench_fresh import fold_imu_bench
    from caf.fields.imu import Imu
    B = fold_imu_bench(Imu(toy_people(np.random.default_rng(2)), 100), 3, reps=1)
    _, world = B.clean(1)
    C = list(e6.imu_cases(B, 1))
    assert len(C) == 2 * 21 * 2 * B.I.M                                    # two test people, 21 sizes, accelerometer or gyroscope, IMUs
    for c in C:
        r = np.asarray(c["run"])
        assert len(r) == c["batch"]["ok"].shape[0] and r.max() < len(world) and len(set(world[r])) == 1
    assert {int(world[c["run"][0]]) for c in C} == {2, 5}
    P = list(e6.imu_pairs(B, 1))
    assert all(np.asarray(c["run"]).max() < len(world) for c in P) and {int(world[c["run"][0]]) for c in P} == {2, 5}


def fake_rig(monkeypatch):
    """36 worlds (cooler, accumulator, pump), one block of 41 or 50 cycles each, the valve stepping every 10 cycles; random signals."""
    from caf import bench_hyd
    rows = []
    for w, (c, a, p) in enumerate((c, a, p) for c in (3, 20, 100) for a in (90, 100, 115, 130) for p in (0, 1, 2)):
        rows += [[c, (100, 90, 80, 73)[(x // 10) % 4], p, a, 0] for x in range(41 + 9 * (w % 2))]
    prof = np.array(rows, int)
    monkeypatch.setattr(hydraulic, "profile", lambda path=None: (prof, hydraulic.PROFILE))
    g = np.random.default_rng(3)
    return bench_hyd.HydBench(signals=g.standard_normal((len(prof), 60, 14)) * 3 + 5)


def test_rig_cases_run_from_e1rs_start_to_the_runs_end(monkeypatch):
    from caf.bench_hyd import H, J
    B = fake_rig(monkeypatch)
    P, i, h = B._test_runs(0)
    assert len(set(P.live[i].tolist())) == 2                                # runs of 41 and 50 cycles: the shorter ones are padded
    C = list(e6l.hyd_cases(B, 0))
    assert len(C) == 21 * J
    for c in C:
        kind, size, typ = c["names"][0].split()
        assert typ == "continuous" and np.array_equal(c["start"], h[c["run"]] - 1) and np.array_equal(c["when"], B.change[i[c["run"]]])
        j = int(np.flatnonzero(c["broken"][0])[0])
        for x, r in enumerate(c["run"]):
            z, y = P.Z[i[r]], c["raw"][x]
            a, b = h[r] * H, P.live[i[r]] * H
            assert np.array_equal(np.delete(y, j, 1), np.delete(z, j, 1))   # one sensor only
            assert np.array_equal(y[:a, j], z[:a, j]) and np.array_equal(y[b:, j], z[b:, j])   # nothing before the start or in the padding
            if kind == "bias":
                assert np.allclose(np.abs(y[a:b, j] - z[a:b, j]), float(size))


def test_e6l_sets_and_folds():
    assert e6l.SETS == ("luo", "hydraulic") and e6l.FIELD == {"luo": "wearables", "hydraulic": "plant"}
    assert e1r.FOLDS["luo"] == 10 and e1r.FOLDS["hydraulic"] == 6 and e6l.TAG == "e6l"
