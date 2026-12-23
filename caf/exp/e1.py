"""E1 (plan 10): who names the broken sensor best? FRESH data, after the freeze (tag freeze-1). VOUCH with caf/recipe.py against B1 to B7,
same protocol as E0 (caf/bench.py). One run; no second run because a number looks bad.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1.py <plant|dsads|realdisp|vtac> <vouch|classic|learned> [--procs 5]
Per-fold outcomes: data/proc/e1/ (not in git). Tables and the test: caf/exp/e1_test.py -> caf/results/e1/.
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

KEEP = ROOT / "data" / "proc" / "e1"
MODES = (2, 3, 4, 5, 6)
OPT = {"plant": recipe.PLANT, "dsads": recipe.WEARABLES, "realdisp": recipe.WEARABLES, "vtac": recipe.ICU}
_B = {}


def get(data, part, raw):
    key = (data, part, raw)
    if key not in _B:
        _B.clear()                                                           # one dataset in memory per process
        if data == "plant":
            from caf.bench_fresh import MmTepBench
            _B[key] = MmTepBench(part)
        elif data in ("dsads", "realdisp"):
            from caf.fields import imu
            _B[key] = bench.ImuBench(imu.fresh(data, raw), reps=8)          # as E0 on PAMAP2
        else:
            from caf.bench_fresh import VtacBench
            _B[key] = VtacBench()
    return _B[key]


def jobs(data, what):
    B = None
    if data == "plant":
        return [(data, what, m, k) for m in MODES for k in range(5)]
    if data in ("dsads", "realdisp"):
        from caf.data import fresh
        n = len(fresh.DSADS["people"]) if data == "dsads" else 17
        return [(data, what, 0, k) for k in range(n)]
    return [(data, what, 0, 0)]


def job(a):
    data, what, part, k = a
    p = KEEP / f"{data}_{what}_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    if what == "b7" and (KEEP / "bad_sd_floor" / f"{data}_b7done_{part}_{k}").exists():
        return f"{data} {part} {k}: B7 already redone"
    t0, B = time.time(), get(data, part, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    icu = data == "vtac"
    if what == "vouch":
        M = {"VOUCH": bench.VouchMethod(fd, tr, OPT[data], split=icu)}
    elif what == "classic":
        from caf.baselines.classic import CLASSIC
        g = [list(tr[i::5]) for i in range(5)] if icu else None
        M = {m.name: bench.Method(m, fd, tr, g, wait=0 if icu else 2) for m in CLASSIC}
    else:
        from caf.baselines import learned as ln
        fd.faulty = bench.faulty_windows(B, k, tr, ln.Supervised.KINDS)
        g = [list(tr[i::4]) for i in range(4)]
        kinds = [ln.Supervised] if icu or what == "b7" else [ln.UnivarAE, ln.GDN, ln.Supervised]
        M = {f"{c.name} s{seed}": bench.Method(c(seed), fd, tr, g, wait=0 if icu else 2) for seed in range(3) for c in kinds}
    r = bench.run(B, k, M)
    if what == "b7":
        return merge_b7(data, part, k, r, t0)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


def merge_b7(data, part, k, r, t0):
    """After the SD-floor fix (round 2): only B7 reads the shared scaler of caf/baselines/classic.py among the learned baselines, so only B7 is
    redone. Its new outcomes replace the old ones in the learned file; B5 and B6 stay as run. The old file is kept in bad_sd_floor/."""
    p, old = KEEP / f"{data}_learned_{part}_{k}.pkl", KEEP / "bad_sd_floor" / f"{data}_learned_{part}_{k}.pkl"
    if not old.exists():
        old.parent.mkdir(exist_ok=True)
        p.replace(old)
    o = pickle.loads(old.read_bytes())
    assert len(o["meta"]) == len(r["meta"]) and all(np.array_equal(a, b) for a, b in zip(o["meta"], r["meta"])), "different cases"
    assert list(o["fam"]) == list(r["fam"]) and np.array_equal(o["world"], r["world"]), "different cases"
    for key in ("code", "null", "delay", "cuts", "false"):
        o[key] = {q: v for q, v in o[key].items() if not q[0].startswith("B7")} | r[key]
    p.write_bytes(pickle.dumps(o))
    (old.parent / f"{data}_b7done_{part}_{k}").write_text("merged\n")
    return f"{p.name}: B7 redone and merged, {len(r['meta'])} cases, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(OPT))
    ap.add_argument("what", choices=("vouch", "classic", "learned", "b7"))
    ap.add_argument("--procs", type=int, default=5)
    ar = ap.parse_args()
    from caf.data import fresh
    if not fresh.frozen():
        raise SystemExit("no tag freeze-1: fresh data stay closed")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data, ar.what)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
