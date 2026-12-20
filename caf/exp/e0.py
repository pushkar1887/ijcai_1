"""E0 (plan 10): the new core, its variants and the baselines on the three DEVELOPMENT datasets, published fault menu, same cases for all.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0.py <plant|wearables|icu> <variants|classic|learned> [--procs 5] [--reps N] [--tag x]
                    .venv\\Scripts\\python -I caf\\exp\\e0.py table <plant|wearables|icu> [--tag x]
Per-fold outcomes: data/proc/e0/ (not in git). Tables: caf/results/e0/.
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

from caf import bench, core  # noqa: E402

O, KEEP, OUT = core.Options, ROOT / "data" / "proc" / "e0", ROOT / "caf" / "results" / "e0"
PLAIN = {"plant": ("between", "floor"), "wearables": ("between", "inside"), "icu": ("timing", "inside")}


def variants(f):
    """Base recipe = the failure study's. Each variant changes one thing; the last ones combine."""
    k, w = PLAIN[f], {"plant": 2, "wearables": 2, "icu": 0}[f]
    v = {"base": O(kinds=k, wait=w), "no gate": O(kinds=k, wait=w, gate=False), "old score": O(kinds=k, wait=w, gate=False, contrast=False),
         "q .90": O(kinds=k, wait=w, q=.9), "q .80": O(kinds=k, wait=w, q=.8), "q .65": O(kinds=k, wait=w, q=.65), "pairs": O(kinds=k, wait=w, smax=2)}
    if f != "icu":
        v |= {"windows 1,4": O(kinds=k, wait=w, windows=(1, 4)), "windows 1,4,8": O(kinds=k, wait=w, windows=(1, 4, 8)),
              "no wait": O(kinds=k, wait=0), "wait 4": O(kinds=k, wait=4)}
    if f == "plant":
        v |= {"+ rise": O(kinds=k + ("rise",), wait=w), "no boundary": O(kinds=k, wait=w, boundary=False)}
    if f == "icu":
        j = k + ("joint",)
        v |= {"gate, old ratio": O(kinds=k, wait=0, contrast=False), "joint": O(kinds=("joint",), wait=0, contrast=False), "joint + parts": O(kinds=j, wait=0),
              "joint + parts, old ratio": O(kinds=j, wait=0, contrast=False), "joint + timing, old ratio": O(kinds=("timing", "joint"), wait=0, contrast=False),
              "joint + parts, old ratio, pairs": O(kinds=j, wait=0, contrast=False, smax=2), "joint + parts, old ratio, q .90": O(kinds=j, wait=0, contrast=False, q=.9)}
    if f != "icu":
        v |= {"gate, old ratio": O(kinds=k, wait=w, contrast=False)}
        for n, kk in (("joint", ("joint",)), ("joint + parts", k + ("joint",)), ("joint + inside", k[1:] + ("joint",))):
            v |= {n: O(kinds=kk, wait=w), f"{n}, 1,4,8": O(kinds=kk, wait=w, windows=(1, 4, 8)), f"{n}, old ratio": O(kinds=kk, wait=w, contrast=False),
                  f"{n}, 1,4,8 old ratio": O(kinds=kk, wait=w, windows=(1, 4, 8), contrast=False)}
    if f == "plant":
        v["joint + parts + rise, 1,4,8 old ratio"] = O(kinds=k + ("rise", "joint"), wait=w, windows=(1, 4, 8), contrast=False)
        v["joint + parts + rise, 1,4 old ratio"] = O(kinds=k + ("rise", "joint"), wait=w, windows=(1, 4), contrast=False)
    if f == "wearables":                                                    # second round: more than one broken sensor
        j = k + ("joint",)
        for n, kw in (("parts + joint, 1,4,8 old ratio", dict(contrast=False)), ("parts + joint, 1,4,8", {})):
            v |= {f"{n}, pairs": O(kinds=j, wait=w, windows=(1, 4, 8), smax=2, **kw)}
        v["windows 1,4,8, pairs"] = O(kinds=k, wait=w, windows=(1, 4, 8), smax=2)
    if f == "plant":                                                        # second round: spike and clipping check added
        s = k + ("shape",)
        for n, kk in (("shape", s), ("shape + joint", s + ("joint",)), ("shape + rise", s + ("rise",))):
            v |= {f"{n}, 1,4,8": O(kinds=kk, wait=w, windows=(1, 4, 8)), f"{n}, 1,4,8 old ratio": O(kinds=kk, wait=w, windows=(1, 4, 8), contrast=False)}
        v["shape"] = O(kinds=s, wait=w)
    last = k + (("shape",) if f == "plant" else ("joint",))                  # third round: the gate, everything else as in the candidate recipe
    kw = dict(kinds=last, wait=w, windows=(1,) if f == "icu" else (1, 4, 8), smax=1 if f == "plant" else 2)      # 820 pairs of sensors: too slow for a sweep
    for n, c in (("old ratio", False), ("contrast", True)):
        v |= {f"R {n}": O(**kw, contrast=c), f"R {n}, clear .5": O(**kw, contrast=c, clear=.5), f"R {n}, clear .7": O(**kw, contrast=c, clear=.7),
              f"R {n}, no gate": O(**kw, contrast=c, gate=False)}
    for x in k:
        v[f"only {x}"] = O(kinds=(x,), wait=w)
    return v


def upgrade(f):
    """Second E0 round (after the review of 2026-12-21): the frozen recipe against one change at a time."""
    from dataclasses import replace
    from caf import recipe
    base = {"plant": recipe.PLANT, "wearables": recipe.WEARABLES, "icu": recipe.ICU}[f]
    v = {"recipe": base}
    if f == "plant":
        v["+ jump"] = replace(base, kinds=base.kinds + ("jump",))
    else:
        v["+ recheck"] = replace(base, recheck=True)
    if f == "icu":
        v["+ quality"] = replace(base, kinds=base.kinds + ("quality",))
        v["+ quality + recheck"] = replace(v["+ quality"], recheck=True)
    return v


_B = {}


def get_bench(f, reps, raw):
    if (f, reps, raw) not in _B:
        if f == "plant":
            b = bench.TepBench(reps=reps or 2)
        elif f == "wearables":
            from caf.fields import imu
            b = bench.ImuBench(imu.pamap2(ROOT / "data" / "proc" / "pamap2", raw), reps=reps or 8)
        else:
            b = bench.IcuBench(pickle.loads((ROOT / "data" / "proc" / "cinc2015" / "e0_cases.pkl").read_bytes()))      # our own cache
        _B[f, reps, raw] = b
    return _B[f, reps, raw]


def job(a):
    f, what, k, reps, tag, names = a
    p = KEEP / f"{f}_{what}{tag}_{k}.pkl"
    t0, B = time.time(), get_bench(f, reps, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    if what in ("variants", "upgrade"):
        M = {n: bench.VouchMethod(fd, tr, o, split=f == "icu") for n, o in (variants if what == "variants" else upgrade)(f).items() if not names or n in names}
    elif what == "classic":
        from caf.baselines.classic import CLASSIC
        g = None if f != "icu" else [list(tr[i::5]) for i in range(5)]
        M = {m.name: bench.Method(m, fd, tr, g, wait=0 if f == "icu" else 2) for m in CLASSIC}
    else:
        from caf.baselines import learned as ln
        fd.faulty = bench.faulty_windows(B, k, tr, ln.Supervised.KINDS)
        g = [list(tr[i::4]) for i in range(4)]
        kinds = [ln.Supervised] if f == "icu" else [ln.UnivarAE, ln.GDN, ln.Supervised]
        M = {}
        for seed in range(3):
            for c in kinds:
                if not names or c.name.split()[0] in names:
                    M[f"{c.name} s{seed}"] = bench.Method(c(seed), fd, tr, g, wait=0 if f == "icu" else 2)
    r = bench.run(B, k, M)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name} {len(r['meta'])} cases {time.time() - t0:.0f} s"


def table(f, tag, at=0.10):
    R, L = {}, []
    for what in ("variants", "upgrade", "classic", "learned"):
        for p in sorted(KEEP.glob(f"{f}_{what}{tag}_[0-9].pkl")):
            R.setdefault(what, []).append(pickle.loads(p.read_bytes()))
    L.append(f"E0 {f}, development data. Net right at a MEASURED false blame of {at} (curve), and at the promised limit. Averages over unseen worlds.")
    L.append("main = medium and large faults without stuck; all = with stuck; small = small faults; two = two broken sensors, exactly / partly named.")
    L.append(f"{'method':28s} {'use':4s} | {'curve main':>10s} {'all':>6s} {'small':>6s} | {'limit .10: false':>16s} {'main [95%]':>22s} {'all':>6s} {'wrong':>6s} | {'.125: false':>11s} {'main':>6s} {'all':>6s} | {'.20: false':>10s} {'main':>6s} | two exact/part")
    for key, rs in R.items():
        if sum(len(np.unique(r["world"])) for r in rs) == 0:
            continue
        o = bench.stack(rs)
        s, sa, sm, s2 = (bench.select(o), bench.select(o, drop=()), bench.select(o, size=0), bench.select(o, n=2, drop=()))
        for q in o["code"]:
            a = {x: i for i, x in enumerate(bench.ALPHAS)}
            fb = lambda i: bench.by_world(o["false"][q][i].astype(float), o["world"])[1].mean()                      # noqa: E731
            m, lo, hi = bench.ci(bench.net(o, q, a[.10], s)[1])
            wr = (o["code"][q][a[.10], sa] == 3).mean()
            c2 = o["code"][q][a[.125], s2]
            L.append(f"{q[0]:28s} {q[1]:4s} | {bench.curve(o, q, s, (at,))[0]:10.3f} {bench.curve(o, q, sa, (at,))[0]:6.3f} {bench.curve(o, q, sm, (at,))[0]:6.3f} | {fb(a[.10]):16.3f} {m:6.3f} [{lo:.3f}, {hi:.3f}] "
                     f"{bench.net(o, q, a[.10], sa)[1].mean():6.3f} {wr:6.3f} | {fb(a[.125]):11.3f} {bench.net(o, q, a[.125], s)[1].mean():6.3f} {bench.net(o, q, a[.125], sa)[1].mean():6.3f} | {fb(a[.20]):10.3f} {bench.net(o, q, a[.20], s)[1].mean():6.3f} | "
                     f"{(c2 == 2).mean():.2f}/{(c2 == 1).mean():.2f}")
    txt = "\n".join(L)
    (OUT / f"{f}{tag}.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", nargs="*", default=[])
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if ar.a == "table":
        table(ar.b, ar.tag)
    else:
        jobs = [(ar.a, ar.b, k, ar.reps, ar.tag, ar.only) for k in range(8 if ar.a == "wearables" else 5)]
        if ar.procs == 1:
            for j in jobs:
                print(job(j), flush=True)
        else:
            with ProcessPoolExecutor(ar.procs) as ex:
                for x in ex.map(job, jobs):
                    print(x, flush=True)
