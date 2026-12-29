"""Round 2 (plan 7.5, 15): VOUCH-2 on DEVELOPMENT data only. PAMAP2, TEP and CinC 2015 (E0's sets) and the four E1 sets, which became
development data once E1 had been studied case by case. Every variant changes the frozen recipe in one named way; the baselines are those of
E1 (rerun after the SD-floor fix) and, for E0's sets, B1 to B4 rerun here with the same fix.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\dev2.py <data> <set> [--procs 2]
    data: pamap2 tep cinc dsads realdisp vtac plant      set: a variant set of VARIANTS, or "classic"
Per-fold outcomes: data/proc/dev2/ (not in git). Tables: caf/exp/dev2_test.py -> caf/results/dev2/.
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

KEEP = ROOT / "data" / "proc" / "dev2"
E0SETS = {"pamap2": "wearables", "tep": "plant", "cinc": "icu"}
FIELD = {"pamap2": "wearables", "dsads": "wearables", "realdisp": "wearables", "tep": "plant", "plant": "plant", "cinc": "icu", "vtac": "icu"}
BASE = {"pamap2": recipe.WEARABLES, "dsads": recipe.WEARABLES, "realdisp": recipe.WEARABLES, "tep": recipe.PLANT, "plant": recipe.PLANT,
        "cinc": recipe.ICU, "vtac": recipe.ICU}


def VARIANTS(name, data):
    """{variant: (Options, relations per target)}. One change at a time from the frozen recipe, then the combinations that survive."""
    b, R, f = BASE[data], replace, FIELD[data]
    v2 = recipe.V2[f][0]
    if name == "r4a":                                                       # round 4, step 2 (plan 5.13): each change on VOUCH-2, VOUCH-2 itself
        cp = v2.kinds + ("copy",)                                           # again (must equal sweep s1), and the combination (rule 3 only)
        return {"V2 check": (v2, 1), "R4A copy": (R(v2, kinds=cp), 1), "R4B context": (R(v2, context=5), 1),
                "R4A+R4B": (R(v2, kinds=cp, context=5), 1)}
    if name == "r5":                                                        # round 5 (plan 5.14): each change on VOUCH-3, VOUCH-3 itself again
        v3 = recipe.V3[f][0]                                                # (must repeat r4a's "R4A copy"), and the ICU's combination
        out = {"V3 check": (v3, 1), "R5C copy branch": (R(v3, branch=("copy",)), 1)}
        if f == "icu":
            out |= {"R5J joint windows": (v3, 1), "R5J+R5C": (R(v3, branch=("copy",)), 1)}
        return out
    sets = {
        "s1": {"frozen": (b, 1), "I2 window": (R(b, shape="window"), 1), "I3 fisher": (R(b, combine="fisher"), 1),
               "I2+I3": (R(b, shape="window", combine="fisher"), 1)},
        "s2": {"I2+I3+I6": (R(b, shape="window", combine="fisher", price=True), 1)} if f != "plant" else {},
        "s3": {"I5": (b, 3), "I2+I3+I5": (R(b, shape="window", combine="fisher"), 3)} if f != "icu" else {},
        "joint": ({"joint only": (R(b, kinds=("joint",)), 1), "joint only, I2": (R(b, kinds=("joint",), shape="window"), 1)}
                  if f != "plant" else {}),
        "s4": ({"I3+I6": (R(b, combine="fisher", price=True), 1)} if f != "plant" else {})              # built on I3, the first clear gain
              | ({"I3+I5": (R(b, combine="fisher"), 3)} if f != "icu" else {})
              | ({"I3+I5+I6": (R(b, combine="fisher", price=True), 3)} if f == "wearables" else {}),
        "s5": {"I2+I5": (R(b, shape="window"), 3)} if f == "plant" else {},                         # the plant's gain was I2 (TEP)
        # Round 3 (plan 5.11): one change at a time on VOUCH-2 (recipe.V2), then the combination of the kept ones (r3c, written after r3a/r3b)
        "r3a": {"M1 kind": (R(v2, combine="kind"), 1), "M1 hmp": (R(v2, combine="hmp"), 1), "M2 reliab": (R(v2, reliab=True), 1)}
               | ({"M3 quality": (R(v2, kinds=v2.kinds + ("quality",)), 1)} if f == "icu" else {"M4 cusum": (R(v2, cusum=True), 1)}),
        "r3b": {"M5 I5+reliab": (R(v2, reliab=True), 3)} if f != "icu" else {},
    }
    return sets[name]


JOINT_ROWS = {"R5J joint windows": "window", "R5J+R5C": "window"}           # R5J: the ICU field fits its joint relation on windows
_B = {}


def get(data, part, copy=False):
    """copy: round 4 (plan 5.13), the fields also compute the copy-of-own-past numbers (R4-A); every other number stays the same. The ICU
    cases then come from the case files with copy numbers added by caf/exp/icu_copy.py (the cases themselves are those of the old files)."""
    if copy and FIELD[data] == "icu":
        key = ("copy", data)
        if key not in _B:
            _B.clear()
            if data == "cinc":
                _B[key] = bench.IcuBench(pickle.loads((ROOT / "data" / "proc" / "cinc2015" / "e0_cases_copy.pkl").read_bytes()))
            else:
                from caf.bench_fresh import VtacBench
                _B[key] = VtacBench(R=pickle.loads((ROOT / "data" / "proc" / "vtac" / "e1_cases_copy.pkl").read_bytes()))
        return _B[key]
    if data in E0SETS:
        import e0
        B = e0.get_bench(E0SETS[data], 0, False)
    else:
        import e1
        B = e1.get(data, part, False)
    if copy and FIELD[data] == "wearables":
        B.I.copy = True
    elif copy and "copy" not in B.kinds:                                    # plant benches pass their kinds to the field
        B.kinds = tuple(B.kinds) + ("copy",)
    return B


def jobs(data, what):
    if data in E0SETS:
        return [(data, what, 0, k) for k in range(8 if data == "pamap2" else 5)]
    import e1
    return [(data, what, p, k) for _, _, p, k in e1.jobs(data, what)]


def job(a):
    data, what, part, k = a
    p = KEEP / f"{data}_{what}_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), get(data, part, copy=what in ("r4a", "r5"))
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    icu = FIELD[data] == "icu"
    if what == "classic":
        from caf.baselines.classic import CLASSIC
        g = [list(tr[i::5]) for i in range(5)] if icu else None
        M = {m.name: bench.Method(m, fd, tr, g, wait=0 if icu else 2) for m in CLASSIC}
    else:
        M = {}
        for name, (opt, nrel) in VARIANTS(what, data).items():
            fd.nrel = nrel                                                  # only fit() reads it; the models keep their relations
            fd.joint_rows = JOINT_ROWS.get(name, "patient")                 # likewise (ICU only; other fields do not read it)
            M[name] = bench.VouchMethod(fd, tr, opt, split=icu, uses=("all",))
            fd.nrel, fd.joint_rows = 1, "patient"
        if not M:
            return f"{p.name}: no variant for {data}"
    r = bench.run(B, k, M)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD))
    ap.add_argument("what")
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all); one GitHub job can take one")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data, ar.what)
    if ar.folds.strip():
        ks = [int(x) for x in ar.folds.split(",") if x.strip()]
        if not set(ks) <= set(range(len(J))):
            raise SystemExit(f"{ar.data} has jobs 0 to {len(J) - 1}, not {ks}")
        J = [J[k] for k in ks]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
