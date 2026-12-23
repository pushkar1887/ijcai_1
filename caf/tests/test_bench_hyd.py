"""Hydraulic bench (plan 7.5) on made-up signals (random, the right shape) with the REAL labels of profile.txt. No sensor file is opened."""
from collections import Counter

import numpy as np
import pytest

from caf import bench
from caf import bench_hyd as bh
from caf.data import fresh
from caf.data import hydraulic as h

pytestmark = pytest.mark.skipif(not h.ZIP.exists(), reason="labels not here")


@pytest.fixture(scope="module")
def B():
    g = np.random.default_rng(0)
    X = g.standard_normal((2205, 60, 14)) * g.uniform(0.5, 50, 14) + g.uniform(-100, 100, 14)
    return bh.HydBench(signals=X)


def test_closed_without_freeze_2(monkeypatch):
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-1")
    with pytest.raises(fresh.Closed):
        bh.HydBench()


def test_cut_rules():
    assert bh.cut(0, 19) == [] and bh.cut(3, 23) == [(3, 23)] and bh.cut(0, 41) == [(0, 41)] and bh.cut(0, 50) == [(0, 50)]
    assert bh.cut(0, 69) == [(0, 69)] and bh.cut(0, 70) == [(0, 50), (50, 70)] and bh.cut(0, 100) == [(0, 50), (50, 100)]
    assert bh.cut(0, 200) == [(0, 50), (50, 100), (100, 150), (150, 200)]
    assert bh.cut(1, 211) == [(1, 51), (51, 101), (101, 151), (151, 211)]                  # remainder of 10 joins the last chunk


def test_worlds_and_runs(B):
    p, _ = h.profile()
    c = p[:, [0, 3, 2]]
    assert len(B.ids) == 36 == len({tuple(r) for r in c.tolist()}) and B.ids == list(range(36))
    first = [int(np.flatnonzero(B.cycle_world == w)[0]) for w in B.ids]
    assert first == sorted(first) and first[0] == 0                                         # numbered in order of first appearance
    for w, cmb in enumerate(B.combo):
        assert (c[B.cycle_world == w] == cmb).all()
    used = np.zeros(len(p), bool)
    for w, a, n in zip(B.world, B.first, B.live):
        cyc = np.arange(a, a + n)
        assert (B.cycle_world[cyc] == w).all() and 20 <= n <= 69 and not used[cyc].any()   # one world, consecutive cycles, no overlap
        used[cyc] = True
    for w, a, b in bh.pieces(B.cycle_world):                                                # a piece is used whole or not at all
        assert used[a:b].all() if b - a >= 20 else not used[a:b].any()
        assert (a == 0 or B.cycle_world[a - 1] != w) and (b == len(p) or B.cycle_world[b] != w)
    assert Counter(Counter(B.world.tolist()).values()) == {1: 33, 5: 3} and Counter(B.live.tolist()) == {41: 35, 50: 12, 60: 1}
    assert sorted(w for w, n in Counter(B.world.tolist()).items() if n == 5) == [0, 12, 24]


def test_runs_hold_the_signals_in_cycle_order():
    g = np.random.default_rng(1)
    X = g.standard_normal((2205, 60, 14))
    b = bh.HydBench(signals=X)
    for r, (a, n) in enumerate(zip(b.first, b.live)):
        assert np.array_equal(b.X[r, : n * 60], X[a: a + n].reshape(-1, 14))
        assert (b.X[r, n * 60:] == X[a + n - 1, -1]).all()                                  # padding = the run's last sample


def test_folds(B):
    tests = [B.worlds(k)[1] for k in B.folds]
    assert sorted(sum(tests, [])) == list(range(36))
    assert all(t == [w for w in range(36) if (w + w // 12) % 6 == k] for k, t in enumerate(tests))   # fold of w = (w + w // 12) % 6
    assert tests[0] == [0, 6, 17, 23, 28, 34] and tests[1] == [1, 7, 12, 18, 29, 35]
    warm = sorted(w for w, n in Counter(B.world.tolist()).items() if n == 5)                        # the long warm-up worlds
    assert warm == [0, 12, 24] and [bh.fold_of(w) for w in warm] == [0, 1, 2]                    # each in its own fold
    for k in B.folds:
        tr, te = B.worlds(k)
        assert len(tr) == 30 and len(te) == 6 and not set(tr) & set(te)
        assert Counter(w // 12 for w in te) == {0: 2, 1: 2, 2: 2}                                 # two worlds of every cooler block
    tr, te = B.worlds(1)
    fd = B.field(tr)
    assert set(fd.data) == set(tr)                                                         # no test world, no extra world in the fit
    P = B._fold(1)
    assert (P.hold == [1, 0]).all()                                                        # period 1 for every sensor, set not detected
    x = [np.concatenate([P.Z[r, : B.live[r] * 60] for r in np.flatnonzero(B.world == w)]) for w in tr]
    mu = np.mean([v.mean(0) for v in x], 0)
    sd = np.sqrt(np.mean([((v - mu) ** 2).mean(0) for v in x], 0))
    assert np.allclose(mu, 0, atol=1e-9) and np.allclose(sd, 1, atol=1e-9)                  # scaled by the training worlds, equal weights


def test_start_list_and_calm_change_split(B):
    p, _ = h.profile()
    assert bh.STARTS == (2, 8, 12, 18, 22, 28) and (B.start + 8 <= B.live).all()
    assert (B.start == np.array(bh.STARTS)[np.arange(len(B.start)) % 6]).all()               # every run >= 28 + 8 cycles: all six starts, in turn
    for a, n, s, ch in zip(B.first, B.live, B.start, B.change):
        v = p[a: a + n, 1]                                                                        # valve level per cycle of the run
        steps = set((np.flatnonzero(np.diff(v) != 0) + 1).tolist())                               # run cycles that begin a new valve level
        assert ch == int(any(s <= t < s + 8 for t in steps))                                      # a real change inside the horizon
        if steps:
            assert steps == {1, 11, 21, 31} and ch == int(s in (8, 18, 28))
        else:
            assert ch == 0                                                                        # warm-up runs: valve 100 throughout, calm
    assert dict(Counter(B.change.tolist())) == {0: 30, 1: 18}                                     # 6 of the 24 runs with start 8, 18, 28 are warm-up


def check_cases(B, k, C, P):
    _, i, _ = B._test_runs(k)
    for c in C:
        n = B.live[i[c["run"]]]
        h0 = c["start"] + 1
        assert set(h0.tolist()) <= set(bh.STARTS) and (h0 + B.horizon <= n).all()          # fault and horizon inside the run
        assert np.array_equal(c["when"], B.change[i[c["run"]]])
        assert c["batch"]["ok"][np.arange(len(n)), c["start"] + B.horizon - 1].all()
        Z0 = P.Z[i[c["run"]]]
        for r in range(len(n)):
            for j in range(14):
                d = c["raw"][r, :, j] != Z0[r, :, j]
                if not c["broken"][r, j]:
                    assert not d.any()
                else:
                    assert not d[: h0[r] * 60].any() and not d[n[r] * 60:].any()             # starts at its cycle, ends with the run
        assert len(c["faults"]) == len(c["names"]) == len(n)
        assert all(f["a"] == h0[r] * 60 and f["b"] == n[r] * 60 and "seed" in f for r, fs in enumerate(c["faults"]) for f in fs)


def test_cases_fit_inside_runs(B):
    sizes = {}
    for k in B.folds:
        C = list(B.cases(k))
        check_cases(B, k, C, B._fold(k))
        _, i, _ = B._test_runs(k)
        per = Counter(r for c in C for r in c["run"].tolist())
        rep = {r for c in C for r, nm in zip(c["run"].tolist(), c["names"]) if "replay" in nm}
        full = [r for r in range(len(i)) if B.start[i[r]] >= 4]
        for r in range(len(i)):
            # 2 large + 1 small + 1 pair, 14 sensors. A replay needs its lag (at least 4 cycles, as MmTepBench) before the start, so at start 2
            # it cannot be placed and its case is dropped, as MmTepBench drops a fault that cannot be placed.
            assert per[r] == 56 if r in full else (per[r] <= 56 and r not in rep)
        kind = Counter((c["size"], int(m)) for c in C for r, m in zip(c["run"].tolist(), c["broken"].sum(1)) if r in full)
        assert kind == {("large", 1): 28 * len(full), ("small", 1): 14 * len(full), ("large", 2): 14 * len(full)}
        sizes[k] = sum(per.values())
    assert all(sizes[k] <= 56 * len(B._test_runs(k)[1]) for k in B.folds)
    a, b = list(B.cases(2)), list(B.cases(2))                                                 # seeded: the same faults again
    assert all(x["names"] == y["names"] and np.array_equal(x["raw"], y["raw"]) for x, y in zip(a, b))


def test_train_cases_and_learned_inputs(B):
    tr, te = B.worlds(3)
    seen, when = set(), Counter()
    for w, c in B.train_cases(3, tr, ("bias", "drift", "noise", "stuck")):
        seen |= set(w.tolist())
        when.update(c["when"].tolist())
        assert set((c["start"] + 1).tolist()) <= set(bh.STARTS) and c["broken"].sum(1).tolist() == [1] * len(w)
        assert c["batch"]["ok"][np.arange(len(w)), c["start"] + B.horizon - 1].all()           # horizon inside the run
    assert seen <= set(tr) and not seen & set(te) and set(when) == {0, 1}
    fd = B.field(tr)
    F = bench.faulty_windows(B, 3, tr, ("bias", "drift", "noise", "stuck"))
    assert set(F) == set(tr) and all(len(x) and np.isfinite(x).all() and set(y.tolist()) <= set(range(14)) for x, y in F.values())
    assert fd.spw == 60 and fd.skip == 1 and list(fd.raw_owner) == list(range(14))
    d = fd.data[tr[0]]
    r = np.flatnonzero(B.world == tr[0])
    assert d["raw"].shape == (len(r), B.X.shape[1], 14) and (d["raw_n"] == B.live[r] * 60).all()


def test_run_end_to_end_fold_0(B):
    from caf.baselines.classic import Simple
    tr, te = B.worlds(0)
    fd = B.field(tr)
    M = {"B1": bench.Method(Simple(), fd, tr, wait=2)}
    o = bench.run(B, 0, M)
    n = sum(len(c["run"]) for c in B.cases(0))
    assert len(o["meta"]) == n and set(np.unique(o["world"])) == set(te) and len(o["world"]) == 10
    assert set(np.unique(o["meta"][:, 4])) == {0, 1} and bench.select(o, when=1).any() and bench.select(o, when=0).any()   # calm / change
    q = ("B1", "one")
    assert o["code"][q].shape == (len(o["cuts"][q]), n) and set(np.unique(o["code"][q])) <= {0, 1, 2, 3}
    assert np.isfinite(np.concatenate(M["B1"].peaks)).all()
