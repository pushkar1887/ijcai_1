"""E6 (plan 10, written down on 2026-12-31 before any code or run; Pushkar's go): how small a fault, how fast, and two at once, on the
development sets DSADS and REALDISP (wearables) and multi-mode TEP (plant), with round 5's folds and benches (caf/exp/dev2.py, get; the
copy numbers on).

(a), (b)  one broken sensor; bias and drift at 1 to 10 SD and noise at k = 0.5 to 3 (faults.draw(..., at=)), on every sensor and sensor type
          in every test run of the fold, starting where E1's faults start; VOUCH-3 ("V3", rule "all") and B1 to B4 on the same cases in one
          bench.run. fam = "<kind> <size> <type>": type acc or gyro (wearables), continuous, boundary or analyser (plant).
(c)       wearables only: two IMUs broken with large faults of E1's menu without stuck, the second at the same window or LATER windows later
          (cut at the run's end); V3's "named completely" (complete()) at the four alphas of bench.ALPHAS, and the same on the healthy runs.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e6.py <dsads|realdisp|plant> [--procs 2] [--folds 0,1]
Outcomes: data/proc/e6/<data>_e6_<part>_<fold>.pkl (not in git). Scored by caf/exp/e6_test.py -> caf/results/e6/e6.txt.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, recipe  # noqa: E402
from caf.data import faults  # noqa: E402
import dev2  # noqa: E402

KEEP = ROOT / "data" / "proc" / "e6"
SETS = ("dsads", "realdisp", "plant")
GRID = {"bias": (1, 2, 3, 4, 5, 6, 8, 10), "drift": (1, 2, 3, 4, 5, 6, 8, 10), "noise": (0.5, 1, 1.5, 2, 3)}
LATER = 8                                                                   # (c): windows between the two starts (8 x 2.56 s)
PAIR_MENU = tuple(x for x in faults.IMU if x != "stuck")


def jobs(data):
    return [(data, "e6", p, k) for _, _, p, k in dev2.jobs(data, "e6")]


def tested(B, k):
    """[(person, first run)]: the fold's test people and where each one's runs start in the stack of clean runs (B.clean): one person on
    DSADS and REALDISP, three on Luo 2020 (caf/bench_fresh.py, fold_imu_bench; E6L)."""
    ps = list(B.worlds(k)[1])
    return list(zip(ps, np.cumsum([0] + [B.I.runs(p) for p in ps[:-1]]).tolist()))


def imu_cases(B, k):
    """(a): one IMU's accelerometer or gyroscope, one kind and size, every run of the test people in turn (one stream for the fold);
    starts as E1 (windows 12 to 20)."""
    from caf.fields.imu import BLOCK
    I = B.I
    I.reference(B.worlds(k)[0])
    g = np.random.default_rng([0, 61, k])
    L, dur = I.L, int(60 * I.fs)
    for p, at in tested(B, k):
        n = I.runs(p)
        for kind, sizes in GRID.items():
            for size in sizes:
                for t, cols in (("acc", slice(0, 3)), ("gyro", slice(3, 6))):
                    for c in range(I.M):
                        br, st = [], []
                        for r in range(n):
                            w0 = int(g.integers(12, 21))
                            a = (r * BLOCK + w0) * L
                            f = faults.draw(kind, g, "large", a, a + dur, len(I.X[p]), I.fs, win=L, ramp=dur, min_lag=dur, at=size)
                            br.append({c: [(cols, f)]}), st.append(w0)
                        bad = np.zeros((n, I.M), bool)
                        bad[:, c] = True
                        q = np.arange(n)
                        yield dict(batch=I.batch(p, q, br), broken=bad, names=[f"{kind} {size:g} {t}"] * n, size="large", run=q + at,
                                   start=np.array(st))


def plant_types(P):
    from caf.bench_fresh import EDGE, J
    return ["boundary" if j in EDGE else ("analyser" if P.hold[j, 0] > 1 else "continuous") for j in range(J)]


def plant_cases(B, k):
    """(a) on the plant: one sensor, one kind and size, every test run of the fold that lasts 4 h past the start (as E1); faults held on
    analysers (faults.held), drift ramp 8 h; starts 4, 8 or 12 h after the process fault."""
    from caf.bench_fresh import H, J
    P, i, h = B._test_runs(k)
    keep = np.flatnonzero(P.live[i] >= h + B.MIN_LEFT)
    i, h = i[keep], h[keep]
    g = np.random.default_rng([0, 61, B.mode, k])
    n, typ = P.Z.shape[1], plant_types(P)
    for kind, sizes in GRID.items():
        for size in sizes:
            for j in range(J):
                Z, good = P.Z[i].copy(), np.ones(len(i), bool)
                for r in range(len(i)):
                    y, f = faults.held(P.Z[i[r], :, j], *P.hold[j], kind, g, "large", h[r] * H, n, H, 8 * H, 4 * H, at=size)
                    if f is None:
                        good[r] = False
                    else:
                        Z[r, :, j] = y
                q = np.flatnonzero(good)
                bad = np.zeros((len(q), J), bool)
                bad[:, j] = True
                yield dict(batch=P.batch(i[q], {j: Z[q][:, :, j]}), raw=Z[q], broken=bad, names=[f"{kind} {size:g} {typ[j]}"] * len(q),
                           size="large", run=keep[q], start=h[q] - 1)


class Cases:
    """A bench's fold k with E6's cases instead of its own (bench.run reads clean(), horizon and cases() only)."""

    def __init__(self, B, k, make):
        self.B, self.make, self.horizon, self.cb = B, make, B.horizon, B.clean(k)

    def clean(self, k):
        return self.cb

    def cases(self, k):
        return self.make(self.B, k)


def complete(S, cut, broken, s1, s2, horizon):
    """(c) for every run: 2 if both and only both broken sensors are named together in a window of [s2, s2 + horizon) before any healthy
    sensor is named from s1 on; 3 if a healthy sensor is named first; 1 if only broken sensors are named, never both together; 0 nobody.
    S (N, T, M) scores, cut a number, broken (N, M), s1 and s2 (N,) windows."""
    over = S > cut
    T = S.shape[1]
    t = np.arange(T)[None]
    live = (t >= s1[:, None]) & (t < (s2 + horizon)[:, None])
    healthy = (over & ~broken[:, None, :]).any(-1) & live
    both = (over == broken[:, None, :]).all(-1) & live & (t >= s2[:, None])
    some = (over & broken[:, None, :]).any(-1) & live
    th = np.where(healthy.any(1), healthy.argmax(1), T)
    tb = np.where(both.any(1), both.argmax(1), T)
    return np.where(tb < th, 2, np.where(th < T, 3, np.where(some.any(1), 1, 0))).astype(np.int8)


def imu_pairs(B, k):
    """(c) cases: per IMU c and run, a partner IMU and two large faults of E1's menu without stuck, drawn as bench.ImuBench._make draws a
    pair; variant 0 both from the same window, variant 1 the second LATER windows later (to the run's end). Both variants on the same runs
    and faults; a run where a fault cannot be placed is left out, as in E1."""
    from caf.fields.imu import BLOCK
    I = B.I
    I.reference(B.worlds(k)[0])
    g = np.random.default_rng([0, 62, k])
    L, dur = I.L, int(60 * I.fs)
    for p, at in tested(B, k):
        n = I.runs(p)
        for c in range(I.M):
            br, names, st, good, bad = ([], []), [], [], [], np.zeros((n, I.M), bool)
            for r in range(n):
                w0 = int(g.integers(12, 21))
                a = (r * BLOCK + w0) * L
                js = [c, int(g.choice([x for x in range(I.M) if x != c]))]
                d, late, nm = {}, {}, []
                for j in js:
                    f0 = faults.draw(str(g.choice(PAIR_MENU)), g, "large", a, a + dur, len(I.X[p]), I.fs, win=L, ramp=dur, min_lag=dur)
                    cols = [slice(0, 3), slice(3, 6), slice(0, 6)][int(g.integers(3))]
                    nm.append("none" if f0 is None else f0["name"])
                    if f0 is not None:
                        d[j] = [(cols, f0)]
                        if j == js[1]:                                      # the second fault later, its own parameters kept
                            a2 = a + LATER * L
                            f0 = dict(f0, a=a2, b=min(a2 + dur, (r + 1) * BLOCK * L))
                        late[j] = [(cols, f0)]
                bad[r, js] = True
                good.append("none" not in nm)
                br[0].append(d), br[1].append(late), names.append("+".join(nm)), st.append(w0)
            q = np.flatnonzero(good)
            for v in (0, 1):
                yield dict(batch=I.batch(p, q, [br[v][x] for x in q]), broken=bad[q], names=[names[x] for x in q], run=q + at, variant=v,
                           start=np.array(st)[q], start2=np.array(st)[q] + LATER * v)


def pairs(B, k, m):
    """(c): V3's outcome of complete() at the four alphas for every pair case, and the same on the healthy runs (E1's placebo)."""
    cb, world = B.clean(k)
    S0 = m.scores(cb)["all"]
    cuts = [m.cut(a, "all") for a in bench.ALPHAS]
    out = dict(world=[], run=[], variant=[], names=[], code=[], null=[])
    for c in imu_pairs(B, k):
        S = m.scores(c["batch"])["all"]
        out["code"].append(np.stack([complete(S, x, c["broken"], c["start"], c["start2"], B.horizon) for x in cuts]))
        out["null"].append(np.stack([complete(S0[c["run"]], x, c["broken"], c["start"], c["start2"], B.horizon) for x in cuts]))
        out["world"].append(world[c["run"]]), out["run"].append(c["run"]), out["variant"].append(np.full(len(c["run"]), c["variant"]))
        out["names"] += list(c["names"])
    for x in ("world", "run", "variant"):
        out[x] = np.concatenate(out[x])
    out["code"], out["null"], out["names"] = np.concatenate(out["code"], 1), np.concatenate(out["null"], 1), np.array(out["names"])
    return out


def job(a):
    data, _, part, k = a
    p = KEEP / f"{data}_e6_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    from caf.baselines.classic import CLASSIC
    t0, B = time.time(), dev2.get(data, part, copy=True)
    tr, _ = B.worlds(k)
    fd, f = B.field(tr), dev2.FIELD[data]
    v3, nrel = recipe.V3[f]
    fd.nrel = nrel                                                          # only fit() reads it, as in dev2.job
    M = {"V3": bench.VouchMethod(fd, tr, v3, uses=("all",))}
    fd.nrel = 1
    M |= {b.name: bench.Method(b, fd, tr, None, wait=2) for b in CLASSIC}  # as E1's classic run (dev2.py, what = classic)
    r = bench.run(Cases(B, k, plant_cases if f == "plant" else imu_cases), k, M)
    if f != "plant":
        r["pairs"] = pairs(B, k, M["V3"])
    p.write_bytes(pickle.dumps(r))
    n2 = len(r["pairs"]["world"]) if "pairs" in r else 0
    return f"{p.name}: {len(r['meta'])} cases, {n2} pair cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all); one GitHub job can take one")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data)
    if ar.folds.strip():
        sel = [int(x) for x in ar.folds.split(",") if x.strip()]
        if not set(sel) <= set(range(len(J))):
            raise SystemExit(f"{ar.data} has jobs 0 to {len(J) - 1}, not {sel}")
        J = [J[i] for i in sel]
    print(f"== e6 {ar.data}: {len(J)} jobs {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
