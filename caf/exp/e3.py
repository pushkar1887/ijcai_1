"""E3 (plan 10, written down on 2026-12-27 before any run): can other detectors use VOUCH's steps? On E1's datasets and cases (development
data since plan 7.5), for B3 (PCA), B4 (regression, remove and re-test), B5 (autoencoder per signal) and B6 (GDN), three arms on the same fits
(caf/fields/detector.py): the detector alone at its own threshold ("own"), alone with the limit from left-out peaks ("lim", step 5 only, as
E1 gave every baseline), and VOUCH around it (steps 2 to 5, VOUCH-3's settings for the field without the copy kind; ICU: split).

    linear   B3, B4: one fit per world left out (and per pair, for the scales), VOUCH's exact rule
    learned  B5, B6 (seed 0): one fit per left-out group of training worlds, E1's 4 groups; not on VTaC (no raw samples)
Every fold checks that its cases are E1's (data/proc/e1/<data>_vouch_<part>_<k>.pkl, where it exists; caf/exp/e3_test.py checks all of them)
and, for the learned detectors, that the per-signal errors give back the detector's own score. The linear folds of DSADS, REALDISP and
multi-mode TEP may run on GitHub (.github/workflows/dev2.yml, what = e3linear).

E3R (plan 10, written down on 2026-12-27; Pushkar's request): the same on the three locked round-2 test sets of plan 7.5 (Luo 2020, VitalDB,
the hydraulic rig), with E1R's benches and cases (caf/exp/e1r.py), outcomes into data/proc/e3r/. The runner refuses to start on them unless
the tag e3r exists and caf/ is unchanged since it; nothing runs on these sets outside that one run.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e3.py <dsads|realdisp|vtac|plant|luo|vitaldb|hydraulic> <linear|learned> [--procs 3]
Tables: caf/exp/e3_test.py [--locked] -> caf/results/e3/e3.txt (e3r.txt)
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
from caf.fields import detector as det  # noqa: E402
import e1  # noqa: E402

KEEP, E1DIR = ROOT / "data" / "proc" / "e3", ROOT / "data" / "proc" / "e1"
KEEP_R, E1RDIR, TAG = ROOT / "data" / "proc" / "e3r", ROOT / "data" / "proc" / "e1r", "e3r"
FIELD = {"dsads": "wearables", "realdisp": "wearables", "plant": "plant", "vtac": "icu", "luo": "wearables", "hydraulic": "plant", "vitaldb": "icu"}
LOCKED, SPLIT = ("luo", "vitaldb", "hydraulic"), ("vtac", "vitaldb")
DETS = {"linear": det.LINEAR, "learned": det.LEARNED}


def jobs(data, what):
    if what == "learned" and data in SPLIT:                                 # ICU benches keep no raw samples (as in E1 and E1R)
        return []
    if data in LOCKED:
        import e1r
        return [(data, what, 0, k) for k in range(e1r.FOLDS[data])]
    return [(data, what, part, k) for _, _, part, k in e1.jobs(data, "vouch")]


def bench_of(data, part, learned):
    if data in LOCKED:
        import e1r
        return e1r.get(data, learned)
    return e1.get(data, part, learned)


def untouched():
    """E3R: the tag e3r exists and caf/ is unchanged since it (tracked files)."""
    import subprocess
    from caf.data import fresh
    if not fresh.frozen(TAG):
        return False
    return subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", TAG, "--", "caf"], capture_output=True).returncode == 0


def job(a):
    data, what, part, k = a
    locked = data in LOCKED
    p = (KEEP_R if locked else KEEP) / f"{data}_{what}_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    if locked and not untouched():
        raise SystemExit(f"{data}: no tag {TAG}, or caf/ differs from it; the locked sets are not read")
    t0, B = time.time(), bench_of(data, part, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    split = data in SPLIT
    opt = replace(recipe.V3[FIELD[data]][0], kinds=("det",))
    group = {w: i for i in range(4) for w in tr[i::4]} if what == "learned" else None
    M, chk = {}, []
    for d in DETS[what]:
        fdD = det.DetectorField(fd, d, 0, group)
        M[f"{d} alone"] = det.RawDetector(fdD, tr, opt.wait, split)
        M[f"VOUCH around {d}"] = det.VouchAround(fdD, tr, opt, split)
        if fdD.learned:                                                     # the per-signal errors give back the detector's own score
            b, mod = fd.data[tr[0]], fdD.fit(tr)
            w = fdD.per_signal(mod, b)
            own = np.stack([w[..., fd.raw_owner == u].max(-1) for u in range(fd.M)], -1)
            chk.append(float(np.max(np.abs(own - fdD.score(mod, b)))))
            if chk[-1] > 1e-9:
                raise SystemExit(f"{data} {part} {k} {d}: per-signal errors do not give the detector's score back ({chk[-1]:.3g})")
    r = bench.run(B, k, M)
    f1 = (E1RDIR if locked else E1DIR) / f"{data}_vouch_{part}_{k}.pkl"    # the cases of E1 (E1R on the locked sets)
    r["e1_checked"] = f1.exists()                                           # on GitHub E1's files are not there: e3_test.py checks them all here
    if f1.exists():
        o = pickle.loads(f1.read_bytes())
        same = len(o["meta"]) == len(r["meta"]) and all(np.array_equal(x, y) for x, y in zip(o["meta"], r["meta"]))
        if not (same and list(o["fam"]) == list(r["fam"]) and np.array_equal(o["world"], r["world"])):
            raise SystemExit(f"{data} {part} {k}: the cases differ from E1's (E1R's); stop")
    elif locked:
        raise SystemExit(f"{data} {k}: E1R's outcome file is missing; stop")
    r["fits"] = {n: len(m.fd.cache) for n, m in M.items() if hasattr(m, "fd")}
    r["own"] = {n: m.own for n, m in M.items() if hasattr(m, "own")}
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, fits {r['fits']}, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD))
    ap.add_argument("what", choices=tuple(DETS))
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--folds", default="", help="comma-separated job numbers (default: all)")
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen() and fresh.frozen("freeze-3")):
        raise SystemExit("no tag freeze-1 or freeze-3")
    if ar.data in LOCKED and not untouched():
        raise SystemExit(f"no tag {TAG}, or caf/ differs from it: the locked sets are not read")
    (KEEP_R if ar.data in LOCKED else KEEP).mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data, ar.what)
    if ar.folds.strip():
        J = [J[int(x)] for x in ar.folds.split(",") if x.strip()]
    print(f"== e3 {ar.data} {ar.what}: {len(J)} folds {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
