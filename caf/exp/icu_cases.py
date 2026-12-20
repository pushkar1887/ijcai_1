"""ICU cases for E0 (CinC 2015) and later E1 (VTaC): relations and inside checks of every record, healthy and with faults of the published menu.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\icu_cases.py [--limit 8] [--workers 8]      -> data/proc/cinc2015/e0_cases.pkl
(-I: the CinC and NSTDB files are untrusted downloads.)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

import study_icu as s  # noqa: E402
from caf.data import faults, nstdb  # noqa: E402

MENU = [faults.GENERAL + faults.ECG] * 2 + [faults.GENERAL + faults.ABP, faults.GENERAL + faults.PPG]
FS, N_LARGE, N_SMALL, N_PAIR = s.FS, 4, 1, 2
BANK = None


def _init():
    global BANK
    BANK = nstdb.load_noise(s.x6.NRAW, FS)


def put(x, c, f):
    """Raw channel with fault f on it; size relative to this patient's own calm stretch."""
    r = x[int(s.CALM[0] * FS): int(s.CALM[1] * FS)]
    return faults.apply(x, f, np.nanmean(r), max(np.nanstd(r), 1e-9), BANK)


def checks(d, win):
    """The five inside numbers of the failure study, plus level and largest peak of the raw signal in units of the calm stretch's SD.
    The first five cannot see a constant offset that began before the window (found in E0: bias 0.000 for every method)."""
    v = s.inside(d, win)
    if np.isnan(v).all():
        return np.r_[v, np.nan, np.nan]
    c = d["x"][int(s.CALM[0] * FS): int(s.CALM[1] * FS)]
    x, mid, sd = d["x"][int(win[0] * FS): int(win[1] * FS)], np.median(c), max(float(np.std(c)), 1e-9)
    return np.r_[v, (np.median(x) - mid) / sd, np.log(np.abs(x - np.median(x)).max() / sd + 1e-6)]


def record(job):
    name, true = job
    g = np.random.default_rng(zlib.crc32(("e0" + name).encode()))
    X = s.raw4(name)
    D = [None if x is None else s.channel(x, c, 240.0) for c, x in enumerate(X)]
    have = [c for c in range(4) if D[c] is not None]
    B = [None if d is None else d["beats"] for d in D]
    dl = np.array([np.nan if B[i] is None or B[j] is None else s.delay(B[i], B[j], s.LAG[i, j]) for i, j in s.PAIRS])
    blank = np.full(len(s.IN) + 2, np.nan)
    ins = lambda D_, w: np.array([blank if d is None else checks(d, w) for d in D_])            # noqa: E731
    out = dict(record=name, true=bool(true), have=have, calm_rel=np.array([s.relations(B, dl, w) for w in s.CALM_WIN]),
               calm_in=np.array([ins(D, w) for w in s.CALM_WIN]), clean={k: (s.relations(B, dl, w), ins(D, w)) for k, w in s.EVAL.items()}, cases=[])
    if not true:
        return out
    for when in ("alarm", "calm"):
        a, b = int(s.FAULT[when][0] * FS), int(s.FAULT[when][1] * FS)
        plan = []
        for c in have:
            names = list(g.permutation(MENU[c]))
            plan += [((c,), (names[k],), "large" if k < N_LARGE else "small") for k in range(N_LARGE + N_SMALL)]
        if len(have) > 2:
            for _ in range(N_PAIR):
                p = tuple(int(v) for v in g.choice(have, 2, replace=False))
                plan.append((p, tuple(str(g.choice(MENU[c])) for c in p), "large"))
        for cs, names, size in plan:
            D2, fs_ = list(D), []
            for c, n in zip(cs, names):
                m = len(X[c])
                f = faults.draw(str(n), g, size, a, min(b, m), m, FS, win=16 * FS, ramp=16 * FS, min_lag=60 * FS)
                D2[c] = s.channel(put(X[c], c, f), c, s.FAULT[when][0])
                fs_.append(f)
            B2 = [None if d is None else d["beats"] for d in D2]
            out["cases"].append(dict(when=when, sensors=cs, names=tuple(map(str, names)), size=size, faults=fs_,
                                     rel=s.relations(B2, dl, s.EVAL[when]), ins=ins(D2, s.EVAL[when])))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ar = ap.parse_args()
    idx = json.loads((s.x6.PROC / "index.json").read_text())
    idx = idx[: ar.limit] if ar.limit else idx
    t0 = time.time()
    with ProcessPoolExecutor(ar.workers, initializer=_init) as ex:
        R = list(ex.map(record, [(r["record"], r["true_alarm"]) for r in idx], chunksize=2))
    for r, i in zip(R, idx):
        r["alarm"] = i.get("alarm")
    p = s.x6.PROC / ("e0_cases_smoke.pkl" if ar.limit else "e0_cases.pkl")
    p.write_bytes(pickle.dumps(R))
    print(f"{len(R)} records, {sum(len(r['cases']) for r in R)} cases, {time.time() - t0:.0f} s -> {p.name}")
