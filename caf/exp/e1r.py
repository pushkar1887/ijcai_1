"""E1R (plan 7.5, 10): E1 once more, with VOUCH-2, on the three round-2 test sets that nobody has looked at: Luo 2020 gait (wearables),
VitalDB with its arrhythmia labels (bedside monitoring), the UCI hydraulic rig (plant). Same protocol, baselines and test as E1. Closed until the
tag freeze-2; one run, no second run because a number looks bad.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r.py <luo|vitaldb|hydraulic> <vouch|classic|learned> [--procs 2]
Per-fold outcomes: data/proc/e1r/ (not in git). Test: caf/exp/e1r_test.py -> caf/results/e1r/.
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

KEEP = ROOT / "data" / "proc" / "e1r"
FOLDS = {"luo": 10, "vitaldb": 1, "hydraulic": 6}
_B = {}


def opt(data):
    """VOUCH-2 recipe of the field (caf/recipe.py, frozen at freeze-2) and its number of relations per target."""
    return {"luo": recipe.V2["wearables"], "vitaldb": recipe.V2["icu"], "hydraulic": recipe.V2["plant"]}[data]


def get(data, raw):
    key = (data, raw)
    if key not in _B:
        _B.clear()
        if data == "luo":
            from caf.bench_fresh import fold_imu_bench
            from caf.fields import imu
            _B[key] = fold_imu_bench(imu.fresh("luo", raw), FOLDS["luo"], reps=8)
        elif data == "vitaldb":
            from caf.bench_fresh import VtacBench
            R = pickle.loads((ROOT / "data" / "proc" / "vitaldb" / "e1r_cases.pkl").read_bytes())                        # our own cache
            _B[key] = VtacBench(R=[r for r in R if r["have"]])              # plan 7.5: the one event that could not be fetched is left out
        else:
            from caf.bench_hyd import HydBench
            _B[key] = HydBench()
    return _B[key]


def job(a):
    data, what, k = a
    p = KEEP / f"{data}_{what}_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), get(data, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    icu = data == "vitaldb"
    if what == "vouch":
        o, nrel = opt(data)
        fd.nrel = nrel
        M = {"VOUCH": bench.VouchMethod(fd, tr, o, split=icu)}
        fd.nrel = 1
    elif what == "classic":
        from caf.baselines.classic import CLASSIC
        g = [list(tr[i::5]) for i in range(5)] if icu else None
        M = {m.name: bench.Method(m, fd, tr, g, wait=0 if icu else 2) for m in CLASSIC}
    else:
        from caf.baselines import learned as ln
        fd.faulty = bench.faulty_windows(B, k, tr, ln.Supervised.KINDS)
        g = [list(tr[i::4]) for i in range(4)]
        kinds = [ln.Supervised] if icu else [ln.UnivarAE, ln.GDN, ln.Supervised]
        M = {f"{c.name} s{seed}": bench.Method(c(seed), fd, tr, g, wait=0 if icu else 2) for seed in range(3) for c in kinds}
    r = bench.run(B, k, M)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FOLDS))
    ap.add_argument("what", choices=("vouch", "classic", "learned"))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated folds (default: all); one GitHub job can take one fold")
    ar = ap.parse_args()
    from caf.data import fresh
    if not fresh.frozen("freeze-2"):
        raise SystemExit("no tag freeze-2: the round-2 test sets stay closed")
    KEEP.mkdir(parents=True, exist_ok=True)
    ks = [int(x) for x in ar.folds.split(",") if x.strip()] or list(range(FOLDS[ar.data]))
    if not set(ks) <= set(range(FOLDS[ar.data])):
        raise SystemExit(f"{ar.data} has folds 0 to {FOLDS[ar.data] - 1}, not {ks}")
    J = [(ar.data, ar.what, k) for k in ks]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
