"""E5L (plan 10, written down on 2026-12-31 before the run; Pushkar's go): E5 on the locked round-2 test sets (Luo 2020, the hydraulic rig,
VitalDB). VOUCH-3 ("V3") and VOUCH-3 with one part removed, one arm at a time on the fold's cases made once (caf/exp/dev2.py, Cases and
merge), with E1R-2's benches (caf/exp/e1r2.py, get), in every fold of E1R. The arms are E5's for the set's field (dev2.E5), with the copy
check as an arm of this run (the kind copy removed: VOUCH-2's options; E5 used round 4's run, which these sets do not have), no boundary rule
(the rig has no boundary sensors) and E5X's arm (dev2.cross) where the field has a joint relation. Refused unless the tag e5l exists.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e5l.py <luo|hydraulic|vitaldb> [--procs 2] [--folds 0,1]
Outcomes: data/proc/e5l/<data>_e5l_0_<fold>.pkl (not in git). Scored by caf/exp/e5_test.py --locked -> caf/results/e5/e5l.txt.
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
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, recipe  # noqa: E402
import dev2  # noqa: E402
import e1r  # noqa: E402
import e1r2  # noqa: E402

KEEP, TAG = ROOT / "data" / "proc" / "e5l", "e5l"
FIELD = e1r2.FIELD
COPY = "no copy check"


def arms(data):
    """{arm: Options}: V3 first, E5's arms of the set's field without the boundary rule, the copy check, and E5X's arm where there is a
    joint relation (on the rig E5X's arm is "no between relations")."""
    f = FIELD[data]
    v3 = recipe.V3[f][0]
    out = {n: o for n, (o, _) in dev2.E5(f).items() if n != "no boundary rule"}             # the rig has no boundary sensors
    out[COPY] = replace(v3, kinds=tuple(k for k in v3.kinds if k != "copy"))                 # VOUCH-2's options
    if "joint" in v3.kinds:
        out[dev2.CROSS] = dev2.cross(f)
    return out


def job(a):
    data, k = a
    p = KEEP / f"{data}_e5l_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), e1r2.get(data)                                    # E1R's bench with the copy numbers, as E1R-2 and E1R-3
    tr, _ = B.worlds(k)
    fd0, icu, nrel = B.field(tr), FIELD[data] == "icu", recipe.V3[FIELD[data]][1]
    C, r = dev2.Cases(B, k), None                                           # the fold's clean runs and cases, made once for every arm
    for name, opt in arms(data).items():
        fd = fd0
        if name in dev2.SPREAD_OFF:                                         # a plant field of the same worlds without spread relations
            from caf.fields import plant, tep
            plant.Plant.spread = tep.Tep.spread = False
            try:
                fd = B.field(tr)
            finally:
                plant.Plant.spread = tep.Tep.spread = True
        fd.nrel = nrel                                                      # only fit() reads it, as in dev2.job
        m = bench.VouchMethod(fd, tr, opt, split=icu, uses=("one", "all") if name == "V3" else ("all",))   # V3's "one": the agreement
        fd.nrel = 1
        x = bench.run(C, k, {name: m})
        r = x if r is None else dev2.merge(r, x)                            # stops if an arm saw other cases
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {len(arms(data))} arms, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated folds (default: all); one GitHub job can take one fold")
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen(TAG) and fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
        raise SystemExit(f"no tag {TAG}: E5L is not written down and pushed, the locked sets stay closed")
    ks = [int(x) for x in ar.folds.split(",") if x.strip()] or list(range(e1r.FOLDS[ar.data]))
    if not set(ks) <= set(range(e1r.FOLDS[ar.data])):
        raise SystemExit(f"{ar.data} has folds 0 to {e1r.FOLDS[ar.data] - 1}, not {ks}")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = [(ar.data, k) for k in ks]
    print(f"== e5l {ar.data}: folds {ks}; arms {', '.join(arms(ar.data))}; {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
