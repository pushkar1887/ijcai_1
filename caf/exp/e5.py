"""E5 (plan 10, written down on 2026-12-30 before any code or run), fewer sensors: VOUCH-3 on DSADS with every subset of 2, 3 and 4 of its 5 IMUs.
Each subset is a bench of its own with E1's case rules and seed (caf/exp/e1.py: bench.ImuBench, reps 8), so its cases differ from the
five-IMU bench's; described only. The arms that remove one part of VOUCH-3 run in caf/exp/dev2.py (variant set e5). Development data only.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e5.py [--procs 4] [--folds 0,1]
Outcomes: data/proc/e5/dsads_units_<IMUs>_<fold>.pkl (not in git). Tables: caf/exp/e5_test.py -> caf/results/e5/e5.txt.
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
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, recipe  # noqa: E402

KEEP = ROOT / "data" / "proc" / "e5"
SUBSETS = [u for n in (2, 3, 4) for u in combinations(range(5), n)]          # 10 + 10 + 5 subsets of the 5 IMUs
_X = {}


def jobs():
    return [(u, k) for u in SUBSETS for k in range(8)]


def name(u, k):
    return f"dsads_units_{''.join(map(str, u))}_{k}.pkl"


def get(u):
    """The DSADS bench with the IMUs u only, as caf/exp/e1.py builds the five-IMU one (bench.ImuBench(imu.fresh("dsads"), reps=8)), copy on."""
    from caf.data import fresh
    from caf.fields import imu
    if not _X:                                                              # one read of the raw data per process
        _X.update({p: fresh.dsads(p)[0] for p in fresh.DSADS["people"]})
    full = [(g * imu.G0, np.deg2rad(1200)) for g in fresh.DSADS["acc_range_g"]]
    I = imu.Imu({p: x[:, list(u)] for p, x in _X.items()}, fresh.DSADS["fs"], [full[m] for m in u])
    I.copy = True
    return bench.ImuBench(I, reps=8)


def job(a):
    u, k = a
    p = KEEP / name(u, k)
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), get(u)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    r = bench.run(B, k, {"V3": bench.VouchMethod(fd, tr, recipe.V3["wearables"][0], uses=("all",))})
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all)")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs()
    if ar.folds.strip():
        J = [J[int(x)] for x in ar.folds.split(",") if x.strip()]
    print(f"== e5 fewer IMUs: {len(J)} jobs {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
