"""E2 code on made-up data only (the fresh data are scored once, by caf/exp/e2.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


def fake_hugadb(raw):
    from caf import bench_fresh as bf
    from caf.fields import imu
    B = object.__new__(bf.HugadbBench)
    B.imu, B.raw, B.seed, B.fs, B.full, B.M = imu, raw, 0, 56.35, (2 * imu.G0, np.deg2rad(2000)), 6
    B.L = int(round(imu.SEC * B.fs))
    g = np.random.default_rng(0)
    B.rec = {}
    for n, T in (("a", 5 * B.L + 7), ("b", 3 * B.L)):
        X = np.concatenate([g.normal(0, 1, (T, 6, 3)) + [0, 0, 9.81], g.normal(0, .3, (T, 6, 3))], -1).astype(np.float32)
        B.rec[n] = dict(X=X, person=1, label=np.zeros(6, np.int8), kind="healthy")
        B.rec[n]["F"] = [B._unit(X[:, m], m) for m in range(6)]
    B.healthy = {1: ["a", "b"]}
    B.reference([1])
    return B


def test_hugadb_batch_pads_short_recordings():
    B = fake_hugadb(raw=True)
    d = B.batch(["a", "b"])
    assert d["A"].shape == (1, 2, 5, 6 * 5 + 1) and d["ok"].tolist() == [[True] * 5, [True] * 3 + [False] * 2]
    assert (d["A"][0, 1, 3:] == 0).all() and np.isnan(d["own"]["inside"][1, 3:]).all()
    S = B.L // max(1, B.L // 32)
    assert d["raw"].shape == (2, 5 * S, 36) and d["raw_n"].tolist() == [5 * S, 3 * S] and (d["raw"][1, 3 * S:] == 0).all()
    from caf.data import faults
    f = faults.draw("bias", np.random.default_rng(1), "large", 2 * B.L, 5 * B.L, len(B.rec["a"]["X"]), B.fs)
    e = B.batch(["a"], [{2: [(slice(0, 3), f)]}])
    assert np.allclose(e["A"][0, 0, :2], d["A"][0, 0, :2]) and not np.allclose(e["A"][0, 0, 2:, 10:15], d["A"][0, 0, 2:, 10:15])


def test_e2_scores_right_and_exact_by_the_written_rule():
    import e2_test as t
    cuts = np.array([0.5, 2.0])
    peak = np.array([[1, 1, 0, 0, 0, 0],                                    # healthy recording, units 0 and 1 high
                     [1, 0, 0, 0, 0, 0],                                    # mixed, unit 0 listed: right and exact at the low cut
                     [1, 1, 0, 0, 0, 0],                                    # mixed, 0 listed, 1 healthy: wrong
                     [1, 0, 0, 0, 0, 0],                                    # mixed, 0 and 2 listed: right, not exact
                     [0, 0, 0, 0, 0, 0]], float)                            # six of six, nobody named
    lab = np.array([[0] * 6, [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0], [1] * 6], np.int8)
    d = dict(kind=np.array(["healthy", "mixed", "mixed", "mixed", "all six"]), label=lab, ok=np.full(5, 10), name=np.arange(5).astype(str),
             peak={("VOUCH", "all"): peak}, cuts={("VOUCH", "all"): cuts})
    F, R, X, e = t.hugadb({0: d}, ("VOUCH", "all"))
    assert F[:, 0].tolist() == [1.0, 0.0] and np.allclose(R[:, 0], [2 / 3, 0]) and np.allclose(X[:, 0], [1 / 3, 1 / 3 * 0])
    assert e[0]["six_none"].tolist() == [1, 1] and e[0]["sens"].tolist() == [3, 0] and e[0]["fpos"].tolist() == [1, 0]
    F = np.array([[0.0], [0.05], [0.2]])
    R = np.array([[0.0], [0.4], [0.9]])
    assert abs(t.eq(F, R, None, None) - (0.4 + 0.5 / 3)) < 1e-9             # interpolated between cuts, as bench.curve does


def test_e2_lbnl_counts_only_the_biased_sensor_alone():
    import e2_test as t
    peak = np.zeros((4, 12))
    peak[0, 1] = 3                                                          # bias day: only the supply air named -> right
    peak[1, [1, 4]] = 3                                                     # bias day: another one too -> not right
    peak[2, 7] = 3                                                          # equipment day with a blame
    d = dict(kind=np.array(["bias", "bias", "equip", "equip"]), ok=np.array([20, 20, 20, 3]), name=np.array(["101", "101", "1", "1"]),
             peak={("VOUCH", "all"): peak}, cuts={("VOUCH", "all"): np.array([1.0])})
    d["world_id"] = d["name"].astype(int)
    F, R = t.lbnl({0: d}, ("VOUCH", "all"))
    assert F.tolist() == [[1.0]] and R.tolist() == [[0.5]]                  # the fourth day has 3 usable hours and does not count


def test_hugadb_copy_numbers_find_a_replayed_gyroscope():
    """VOUCH-3 on HuGaDB (plan 10, E2): the copy numbers of a recording, as the wearable field computes them for a person's recording."""
    B = fake_hugadb(raw=False)
    g = np.random.default_rng(3)
    T = 8 * B.L
    X = np.concatenate([g.normal(0, 1, (T, 6, 3)) + [0, 0, 9.81], g.normal(0, .3, (T, 6, 3))], -1).astype(np.float32)
    X[6 * B.L:7 * B.L, 2, 3:6] = X[B.L:2 * B.L, 2, 3:6]                     # unit 2's gyroscope plays back its second window
    B.rec["c"] = dict(X=X, person=1, label=np.zeros(6, np.int8), kind="healthy", F=[B._unit(X[:, m], m) for m in range(6)])
    B.copy = True
    d = B.batch(["c", "b"])
    cp = d["own"]["copy"]
    assert cp.shape == (2, 8, 6, 2) and np.isfinite(cp).all() and (cp[1, 3:] == 0).all()
    assert cp[0, 6, 2, 1] > 6.0                                             # an exact copy: the cap log 1000
    rest = np.delete(cp[0].reshape(8, 12), 2 * 2 + 1, 1)
    assert rest.max() < 1.5 and cp[0, :2].max() == 0                        # nothing else repeats; no match before the third window
    assert np.array_equal(B.batch(["c"])["own"]["copy"][0], cp[0])          # computed once, the same every time
    import pytest
    from caf.data import faults
    f = faults.draw("bias", np.random.default_rng(1), "large", 2 * B.L, 5 * B.L, T, B.fs)
    with pytest.raises(ValueError):
        B.batch(["c"], [{2: [(slice(0, 3), f)]}])
    B.copy = False
    assert "copy" not in B.batch(["c"])["own"]


def test_e2_vouch2_is_shown_and_never_the_best_baseline():
    import e2_test as t
    z, c = np.zeros((3, 6)), np.array([1.0])
    keys = [("VOUCH", "all"), ("VOUCH", "one"), ("VOUCH-2", "all"), ("VOUCH-2", "one"), ("B1", "one"), ("UnivarAE s0", "one"), ("UnivarAE s1", "one")]
    D = {0: dict(peak={q: z for q in keys}, cuts={q: c for q in keys})}
    assert t.groups(D) == {"VOUCH": [("VOUCH", "all")], "VOUCH-2": [("VOUCH-2", "all")], "B1": [("B1", "one")],
                           "UnivarAE": [("UnivarAE s0", "one"), ("UnivarAE s1", "one")]}
    F, R = np.array([[0.0], [0.1]]), np.array([[0.0], [0.5]])
    L = []
    t.compare("x", {"VOUCH": [(F, R * 0.8)], "VOUCH-2": [(F, R * 1.2)], "B1": [(F, R)]}, lambda g: (np.array([0]), np.array([0])), L)
    assert "against best baseline" not in L[0] and "(B1)" in L[-1] and "VOUCH-3 minus VOUCH-2 (shown, not tested): -0.200" in L[1]
