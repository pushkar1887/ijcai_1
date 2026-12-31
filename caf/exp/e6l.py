"""E6L (plan 10, written down on 2026-12-31 before the run; Pushkar's go): E6 once on the locked round-2 test sets with a level to shift,
Luo 2020 (wearables) and the hydraulic rig (plant), with E1R's folds and benches (caf/exp/e1r2.py, get; the copy numbers on). VitalDB is not
used, for E6's reason for VTaC (the same bench: the ICU's artifacts, one decision per event). E6's size grid, methods (VOUCH-3 rule "all"
and B1 to B4 on the same cases in one bench.run) and two at once (Luo); Luo's fold has three test people (caf/exp/e6.py, tested), and the
rig's faults run from E1R's start cycle to the run's end (as caf/bench_hyd.py, HydBench._make). Refused unless the tag e6l exists.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e6l.py <luo|hydraulic> [--procs 2] [--folds 0,1]
Outcomes: data/proc/e6l/<data>_e6l_0_<fold>.pkl (not in git). Scored by caf/exp/e6_test.py --locked -> caf/results/e6/e6l.txt.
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
import e1r  # noqa: E402
import e1r2  # noqa: E402
import e6  # noqa: E402

KEEP, TAG = ROOT / "data" / "proc" / "e6l", "e6l"
SETS = ("luo", "hydraulic")
FIELD = {d: e1r2.FIELD[d] for d in SETS}


def hyd_cases(B, k):
    """(a) on the rig: one sensor (all 14 are continuous), one kind and size, every test run of the fold that leaves E1R's 8 cycles, from
    E1R's start cycle of the run to the run's end (not into the padding), drift ramp 8 cycles; `when` as E1R (a labelled real change
    inside the horizon). One stream for the fold."""
    from caf.bench_hyd import H, J
    P, i, h = B._test_runs(k)
    keep = np.flatnonzero(P.live[i] >= h + B.MIN_LEFT)
    i, h = i[keep], h[keep]
    g = np.random.default_rng([0, 61, k])
    for kind, sizes in e6.GRID.items():
        for size in sizes:
            for j in range(J):
                Z, good = P.Z[i].copy(), np.ones(len(i), bool)
                for r in range(len(i)):
                    y, f = faults.held(P.Z[i[r], :, j], *P.hold[j], kind, g, "large", h[r] * H, P.live[i[r]] * H, H, 8 * H, 4 * H, at=size)
                    if f is None:
                        good[r] = False
                    else:
                        Z[r, :, j] = y
                q = np.flatnonzero(good)
                bad = np.zeros((len(q), J), bool)
                bad[:, j] = True
                yield dict(batch=P.batch(i[q], {j: Z[q][:, :, j]}), raw=Z[q], broken=bad, names=[f"{kind} {size:g} continuous"] * len(q),
                           size="large", run=keep[q], start=h[q] - 1, when=B.change[i[q]])


def job(a):
    data, k = a
    p = KEEP / f"{data}_e6l_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    from caf.baselines.classic import CLASSIC
    t0, B = time.time(), e1r2.get(data)                                    # E1R's bench with the copy numbers, as E1R-2, E1R-3, E5L
    tr, _ = B.worlds(k)
    fd, f = B.field(tr), FIELD[data]
    v3, nrel = recipe.V3[f]
    fd.nrel = nrel                                                          # only fit() reads it, as in e6.job
    M = {"V3": bench.VouchMethod(fd, tr, v3, uses=("all",))}
    fd.nrel = 1
    M |= {b.name: bench.Method(b, fd, tr, None, wait=2) for b in CLASSIC}  # as E1R's classic run and E6
    r = bench.run(e6.Cases(B, k, hyd_cases if f == "plant" else e6.imu_cases), k, M)
    if f != "plant":
        r["pairs"] = e6.pairs(B, k, M["V3"])
    p.write_bytes(pickle.dumps(r))
    n2 = len(r["pairs"]["world"]) if "pairs" in r else 0
    return f"{p.name}: {len(r['meta'])} cases, {n2} pair cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated folds (default: all); one GitHub job can take one fold")
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen(TAG) and fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
        raise SystemExit(f"no tag {TAG}: E6L is not written down and pushed, the locked sets stay closed")
    ks = [int(x) for x in ar.folds.split(",") if x.strip()] or list(range(e1r.FOLDS[ar.data]))
    if not set(ks) <= set(range(e1r.FOLDS[ar.data])):
        raise SystemExit(f"{ar.data} has folds 0 to {e1r.FOLDS[ar.data] - 1}, not {ks}")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = [(ar.data, k) for k in ks]
    print(f"== e6l {ar.data}: folds {ks}; {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
