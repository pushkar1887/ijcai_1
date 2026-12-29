"""E1R-3 (plan 10, written down on 2026-12-29 before the run, at Pushkar's word): VOUCH-3 with round 5's two changes together, R5C (the copy
kind as a branch of its own, every field) and R5J (the ICU joint relation fitted on windows; it exists only in the ICU, so on the plant and on
wearables the arm is R5C alone), on the locked round-2 test sets of E1R and E1R-2, with the E1R test unchanged. Fifth use of these sets.

Two arms on the same cases, in one run:
    "VOUCH"     the combination, exactly sweep r5's arm "R5J+R5C" (ICU) and "R5C copy branch" (plant, wearables) of caf/exp/dev2.py;
    "V3 check"  VOUCH-3 again (recipe.V3), so that the combination is compared with VOUCH-3 on the same machine; it must repeat E1R-2's
                outcome file, up to the CPU kernel of plan 5.13 (counted by the test, not a stop).
Only VOUCH runs; the baselines are E1R's outcome files. Where they are here (data/proc/e1r/), the cases are checked against both baseline
files and the run stops if any differs; on GitHub they are not, and caf/exp/e1r3_test.py makes the same check before it scores anything.
One run; no second run because a number looks bad.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1r3.py <luo|vitaldb|hydraulic> [--procs 2] [--folds 0,1]
Per-fold outcomes: data/proc/e1r3/ (not in git). Test: caf/exp/e1r3_test.py -> caf/results/e1r3/.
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
import e1r  # noqa: E402
import e1r2  # noqa: E402

KEEP, OLD, TAG = ROOT / "data" / "proc" / "e1r3", ROOT / "data" / "proc" / "e1r", "e1r3"
FIELD = e1r2.FIELD


def arms(data):
    """{arm: (Options, relations per target, how the ICU fits its joint relation)}: the combination and VOUCH-3, as in sweep r5."""
    v3, nrel = recipe.V3[FIELD[data]]
    return {"VOUCH": (replace(v3, branch=("copy",)), nrel, "window" if FIELD[data] == "icu" else "patient"),
            "V3 check": (v3, nrel, "patient")}


def same_cases(a, b):
    return (len(a["meta"]) == len(b["meta"]) and all(np.array_equal(x, y) for x, y in zip(a["meta"], b["meta"]))
            and list(a["fam"]) == list(b["fam"]) and np.array_equal(a["world"], b["world"]))


def job(a):
    data, k = a
    p = KEEP / f"{data}_vouch_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), e1r2.get(data)                                    # E1R's bench with the copy numbers, exactly as E1R-2
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    M = {}
    for name, (opt, nrel, rows) in arms(data).items():
        fd.nrel, fd.joint_rows = nrel, rows                                 # only fit() reads them; the models keep what they fitted
        M[name] = bench.VouchMethod(fd, tr, opt, split=data == "vitaldb")
        fd.nrel, fd.joint_rows = 1, "patient"
    r = bench.run(B, k, M)
    checked = []
    for what in ("classic", "learned"):                                     # E1R's baselines, where they are on this machine
        q = OLD / f"{data}_{what}_0_{k}.pkl"
        if q.exists():
            if not same_cases(pickle.loads(q.read_bytes()), r):
                raise SystemExit(f"{data} fold {k}: the cases differ from E1R's ({what}); stop")
            checked.append(what)
    p.write_bytes(pickle.dumps(r))
    return (f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, cases equal to E1R's "
            f"{' and '.join(checked) or 'not checked here (no E1R files on this machine)'}, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated folds (default: all); one GitHub job can take one fold")
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen(TAG) and fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
        raise SystemExit(f"no tag {TAG}: E1R-3 is not written down and pushed, the locked sets stay closed")
    ks = [int(x) for x in ar.folds.split(",") if x.strip()] or list(range(e1r.FOLDS[ar.data]))
    if not set(ks) <= set(range(e1r.FOLDS[ar.data])):
        raise SystemExit(f"{ar.data} has folds 0 to {e1r.FOLDS[ar.data] - 1}, not {ks}")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = [(ar.data, k) for k in ks]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
