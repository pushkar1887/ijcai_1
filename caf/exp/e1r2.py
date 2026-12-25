"""E1R-2 (plan 10, written down on 2026-12-24 before any round-3 sweep): VOUCH-3 (caf/recipe.py, V3, frozen at the tag freeze-3) on the same
locked round-2 test sets as E1R, with the E1R test unchanged. Only VOUCH runs again: the baselines' E1R outcome files are copied unchanged, and
the test stops if any case differs (the cases come from fixed seeds). One run; no second run because a number looks bad.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r2.py <luo|vitaldb|hydraulic> [--procs 2]
Per-fold outcomes: data/proc/e1r2/ (not in git). Test: caf/exp/e1r2_test.py -> caf/results/e1r2/.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, recipe  # noqa: E402
import e1r  # noqa: E402

KEEP, OLD = ROOT / "data" / "proc" / "e1r2", ROOT / "data" / "proc" / "e1r"
FIELD = {"luo": "wearables", "vitaldb": "icu", "hydraulic": "plant"}


def get(data):
    """E1R's bench; when VOUCH-3 has the kind "copy" (plan 5.13) the fields also compute the copy numbers, as in sweep r4a (caf/exp/dev2.py,
    get): Luo through its wearable field, the hydraulic rig through its plant field, VitalDB from E1R's case file with the copy numbers added
    by caf/exp/icu_copy.py vitaldb (inside this run; the cases themselves are E1R's, which job() checks)."""
    if "copy" not in recipe.V3[FIELD[data]][0].kinds:
        return e1r.get(data, False)
    if data == "vitaldb":
        from caf.bench_fresh import VtacBench
        R = pickle.loads((ROOT / "data" / "proc" / "vitaldb" / "e1r_cases_copy.pkl").read_bytes())                       # icu_copy.py vitaldb
        return VtacBench(R=[r for r in R if r["have"]])                     # as E1R: the one event that could not be fetched is left out
    B = e1r.get(data, False)
    if data == "luo":
        B.I.copy = True
    elif "copy" not in B.kinds:                                             # the hydraulic bench passes its kinds to the field
        B.kinds = tuple(B.kinds) + ("copy",)
    return B


def job(a):
    data, k = a
    p = KEEP / f"{data}_vouch_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), get(data)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    o, nrel = recipe.V3[FIELD[data]]
    fd.nrel = nrel
    r = bench.run(B, k, {"VOUCH": bench.VouchMethod(fd, tr, o, split=data == "vitaldb")})
    fd.nrel = 1
    for what in ("classic", "learned"):                                     # the baselines of E1R, on exactly the same cases
        b = pickle.loads((OLD / f"{data}_{what}_0_{k}.pkl").read_bytes())
        same = len(b["meta"]) == len(r["meta"]) and all(np.array_equal(x, y) for x, y in zip(b["meta"], r["meta"]))
        if not (same and list(b["fam"]) == list(r["fam"]) and np.array_equal(b["world"], r["world"])):
            raise SystemExit(f"{data} fold {k}: the cases differ from E1R's ({what}); stop")
    p.write_bytes(pickle.dumps(r))
    for what in ("classic", "learned"):
        shutil.copyfile(OLD / f"{data}_{what}_0_{k}.pkl", KEEP / f"{data}_{what}_0_{k}.pkl")
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD))
    ap.add_argument("--procs", type=int, default=2)
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
        raise SystemExit("no tag freeze-3: VOUCH-3 is not frozen, the locked sets stay closed")
    if not hasattr(recipe, "V3"):
        raise SystemExit("caf/recipe.py has no V3")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = [(ar.data, k) for k in range(e1r.FOLDS[ar.data])]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
