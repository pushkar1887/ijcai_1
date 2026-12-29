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

Round 5 (plan 5.14, written down on 2026-12-29 before any code), --r5: on the seven development sets (E1's four and PAMAP2, TEP,
CinC 2015), the arms of E3 (with the boundary fix of step 0a) and, around each detector, VOUCH with the field's inside checks as further
parts, with and without the copy kind; in the linear job also the controls without a detector (checks alone, checks + copy alone). VOUCH-3's
settings of the field with these kinds. Outcomes into data/proc/e3r5/. On E1's sets the arms "alone" and "VOUCH around" must repeat E3's
files (checked here where those files exist, and by caf/exp/e3_r5_test.py), except B5 and B6 around the detector on the plant (step 0a).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e3.py <dsads|realdisp|vtac|plant|luo|vitaldb|hydraulic> <linear|learned> [--procs 3]
                   .venv\\Scripts\\python -I caf\\exp\\e3.py <dsads|realdisp|vtac|plant|pamap2|tep|cinc> <linear|learned> --r5
Tables: caf/exp/e3_test.py [--locked] -> caf/results/e3/e3.txt (e3r.txt); round 5: caf/exp/e3_r5_test.py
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
# Round 5 (plan 5.14)
KEEP5 = ROOT / "data" / "proc" / "e3r5"
R5 = ("dsads", "realdisp", "vtac", "plant", "pamap2", "tep", "cinc")
FIELD5 = {"pamap2": "wearables", "tep": "plant", "cinc": "icu"} | {d: FIELD[d] for d in ("dsads", "realdisp", "vtac", "plant")}
SPLIT5 = ("vtac", "cinc")
CHECKS = {"wearables": ("inside",), "icu": ("inside",), "plant": ("floor", "shape")}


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


# ---------------------------------------------------------------------------------------------- round 5 (plan 5.14)
def jobs_r5(data, what):
    import dev2
    if what == "learned" and data in SPLIT5:                                # ICU benches keep no raw samples
        return []
    if data in dev2.E0SETS:
        return [(data, what, 0, k) for k in range(8 if data == "pamap2" else 5)]
    return [(data, what, part, k) for _, _, part, k in e1.jobs(data, "vouch")]


def bench_r5(data, part, learned):
    """The bench of round 2's sweeps (E1's for E1's sets) with the copy numbers, as caf/exp/dev2.get(copy=True) gives it; learned: raw samples."""
    import dev2
    if FIELD5[data] == "icu":
        return dev2.get(data, part, copy=True)
    if data in dev2.E0SETS:
        import e0
        B = e0.get_bench(dev2.E0SETS[data], 0, learned)
    else:
        B = e1.get(data, part, learned)
    if FIELD5[data] == "wearables":
        B.I.copy = True
    elif "copy" not in B.kinds:
        B.kinds = tuple(B.kinds) + ("copy",)
    return B


def same_codes(a, b, arms):
    """{arm: outcomes equal} for the arms both files have."""
    return {q: bool(np.array_equal(a["code"][q], b["code"][q]) and np.array_equal(a["null"][q], b["null"][q]) and np.array_equal(a["false"][q], b["false"][q]))
            for q in arms if q in a["code"] and q in b["code"]}


def job_r5(a):
    import dev2
    data, what, part, k = a
    p = KEEP5 / f"{data}_{what}_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), bench_r5(data, part, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    f, split = FIELD5[data], data in SPLIT5
    o3 = recipe.V3[f][0]
    ck = CHECKS[f]
    if "copy" not in fd.kinds or not all(c in fd.kinds for c in ck):
        raise SystemExit(f"{data}: the field lacks {ck} or the copy kind")
    base = det.FitCache(fd)
    opt = replace(o3, kinds=("det",))
    group = {w: i for i in range(4) for w in tr[i::4]} if what == "learned" else None
    M = {}
    if what == "linear":                                                    # the controls: VOUCH's steps on the checks only, no detector
        for nm, ks in (("checks", ck), ("checks + copy", ck + ("copy",))):
            M[f"{nm} alone"] = bench.VouchMethod(base, tr, replace(o3, kinds=ks), split=split, uses=("all",))
    for d in DETS[what]:
        fdD = det.DetectorField(fd, d, 0, group)
        M[f"{d} alone"] = det.RawDetector(fdD, tr, opt.wait, split)
        M[f"VOUCH around {d}"] = det.VouchAround(fdD, tr, opt, split)
        for nm, ks in (("checks", ck), ("checks + copy", ck + ("copy",))):
            M[f"VOUCH around {d} + {nm}"] = det.VouchAround(det.WithChecks(fdD, ks, base), tr, replace(o3, kinds=("det",) + ks), split)
        if fdD.learned:                                                     # the per-signal errors give back the detector's own score
            b, mod = fd.data[tr[0]], fdD.fit(tr)
            w = fdD.per_signal(mod, b)
            own = np.stack([w[..., fd.raw_owner == u].max(-1) for u in range(fd.M)], -1)
            if float(np.max(np.abs(own - fdD.score(mod, b)))) > 1e-9:
                raise SystemExit(f"{data} {part} {k} {d}: per-signal errors do not give the detector's score back")
    r = bench.run(B, k, M)
    ref = (E1DIR / f"{data}_vouch_{part}_{k}.pkl") if data not in dev2.E0SETS else (dev2.KEEP / f"{data}_r4a_{part}_{k}.pkl")
    r["cases_checked"] = ref.exists()                                      # E1's cases (round 2's on PAMAP2, TEP, CinC); on GitHub: e3_r5_test.py
    if ref.exists():
        o = pickle.loads(ref.read_bytes())
        if not (np.array_equal(o["meta"], r["meta"]) and list(o["fam"]) == list(r["fam"]) and np.array_equal(o["world"], r["world"])):
            raise SystemExit(f"{data} {part} {k}: the cases differ from {ref.name}; stop")
    e3f = KEEP / f"{data}_{what}_{part}_{k}.pkl"                            # E3's own file: its arms must come back exactly
    r["e3_same"] = None
    if e3f.exists():
        old = pickle.loads(e3f.read_bytes())
        r["e3_same"] = same_codes(r, old, [q for q in old["code"]])
        bad = [q for q, v in r["e3_same"].items() if not v and not (data == "plant" and what == "learned" and q[0].startswith("VOUCH around"))]
        if bad:
            raise SystemExit(f"{data} {part} {k}: E3's arms {bad} do not come back; stop")
    r["fits"] = {n: len(m.fd.cache) for n, m in M.items() if hasattr(m, "fd") and hasattr(m.fd, "cache")}
    r["base_fits"] = len(base._c)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen worlds, {len(M)} arms, E3 repeated {r['e3_same']}, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FIELD) + ("pamap2", "tep", "cinc"))
    ap.add_argument("what", choices=tuple(DETS))
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--folds", default="", help="comma-separated job numbers (default: all)")
    ap.add_argument("--r5", action="store_true", help="round 5 (plan 5.14): the E3 line's arms on the seven development sets")
    ar = ap.parse_args()
    if ar.r5:
        from caf.data import fresh
        if not (fresh.frozen() and fresh.frozen("freeze-3")):
            raise SystemExit("no tag freeze-1 or freeze-3")
        if ar.data not in R5:
            raise SystemExit(f"round 5 runs on the development sets {R5} only")
        KEEP5.mkdir(parents=True, exist_ok=True)
        J = jobs_r5(ar.data, ar.what)
        if ar.folds.strip():
            J = [J[int(x)] for x in ar.folds.split(",") if x.strip()]
        print(f"== e3 r5 {ar.data} {ar.what}: {len(J)} folds {time.strftime('%H:%M:%S')}", flush=True)
        if ar.procs == 1:
            for j in J:
                print(job_r5(j), flush=True)
        else:
            with ProcessPoolExecutor(ar.procs) as ex:
                for x in ex.map(job_r5, J):
                    print(x, flush=True)
        raise SystemExit(0)
    if ar.data not in FIELD:
        raise SystemExit(f"E3 runs on {tuple(FIELD)}")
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
