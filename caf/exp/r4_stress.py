"""Round 4, report 3 (plan 5.13; reported, not part of the rule): how the copy check fares when the replay is not an exact copy. One development
set per field (PAMAP2, TEP, CinC 2015), every fold, one broken sensor, replay cases only, in three forms drawn with the menu's lag rule from
seeds of their own: the exact replay, the replay plus fresh white noise at the sensor's own noise level, the replay times a gain k ~ U(0.95,
1.05) about the healthy mean (caf/data/faults.py, replay_noise and replay_gain). The clean runs, fits and limits are those of sweep r4a.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\r4_stress.py <pamap2|tep|cinc> [--procs 2]     then  r4_stress.py table
Per-fold outcomes: data/proc/dev2/<data>_r4s_0_<fold>.pkl (not in git). Table: caf/results/dev2/r4_stress.txt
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

from caf import bench  # noqa: E402
import dev2  # noqa: E402

FORMS = ("replay", "replay_noise", "replay_gain")
KEEP, OUT = dev2.KEEP, ROOT / "caf" / "results" / "dev2" / "r4_stress.txt"
SEED = 31                                                                   # the main cases use 11 (plant) and 12 (wearables)


def imu_cases(B, k):
    g = np.random.default_rng([B.seed, SEED, k])
    B.I.reference(B.worlds(k)[0])
    for f in FORMS:
        yield from B._make(B.people[k], g, [("large", 1)] * 2, (f,))


def tep_cases(B, k):
    T, s = B.T, B.s
    i, h = B._runs(k)
    keep = np.flatnonzero(T.live[i] >= h + s.MIN_LEFT)
    g = np.random.default_rng([B.seed, SEED, k])
    for f in FORMS:
        yield from B._make(i[keep], h[keep], keep, [("large", 1)], range(s.J), g, (f,))


class Stress:
    """The bench of sweep r4a with other cases: same worlds, field, clean runs and cuts."""

    def __init__(self, B, cases):
        self.B, self._cases, self.horizon, self.name = B, cases, B.horizon, B.name

    def __getattr__(self, a):
        return getattr(self.B, a)

    def cases(self, k):
        return self._cases(self.B, k)


def job(a):
    data, k = a
    p = KEEP / f"{data}_r4s_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, icu = time.time(), data == "cinc"
    if icu:                                                                 # the same records, fit and clean runs; the cases are the stress cases
        B = bench.IcuBench(pickle.loads((ROOT / "data" / "proc" / "cinc2015" / "e0_stress_copy.pkl").read_bytes()))         # icu_copy.py --stress
        S = Stress(B, lambda B, k: (c for c in bench.IcuBench.cases(B, k) if len(c["broken"])))     # all large: no batch of small ones
    else:
        B = dev2.get(data, 0, copy=True)
        S = Stress(B, imu_cases if data == "pamap2" else tep_cases)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    M = {n: bench.VouchMethod(fd, tr, o, split=icu, uses=("all",)) for n, (o, _) in dev2.VARIANTS("r4a", data).items()}
    r = bench.run(S, k, M)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {time.time() - t0:.0f} s"


def table():
    import dev2_test as d2
    import e1_test as t
    L = [__doc__.splitlines()[0], ""]
    for d in ("pamap2", "tep", "cinc"):
        o = d2.stack(KEEP, d, "r4s")
        if o is None:
            L.append(f"{d}: no outcomes yet")
            continue
        al = d2.ALPHA[d]
        a = bench.ALPHAS.index(al)
        L.append(f"== {d}: promise {al}; net right at equal false blame / at the promised limit")
        L.append(f"   {'config':14s}" + "".join(f"{f:>22s}" for f in FORMS))
        for q in o["code"]:
            row = []
            for f in FORMS:
                s = bench.select(o, drop=None, only=(f,))
                F, N = t.per_world(o, q, s)
                row.append(f"{t.value([(F, N)], np.arange(F.shape[1]), al):.3f} / {bench.net(o, q, a, s)[1].mean():.3f} ({s.sum()})")
            L.append(f"   {q[0]:14s}" + "".join(f"{x:>22s}" for x in row))
        L.append("")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=("pamap2", "tep", "cinc", "table"))
    ap.add_argument("--procs", type=int, default=2)
    ar = ap.parse_args()
    if ar.data == "table":
        table()
        raise SystemExit
    KEEP.mkdir(parents=True, exist_ok=True)
    J = [(ar.data, k) for k in range(8 if ar.data == "pamap2" else 5)]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
