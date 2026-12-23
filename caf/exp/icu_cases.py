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


def sized(x):
    """Can a fault be sized on this channel? Only if its calm stretch (the size reference) has data that move (found in E1 on VTaC, after the
    freeze: a channel with no calm data gave faults of size NaN, a flat one faults of size about 0, so 12 test "faults" were none)."""
    r = x[int(s.CALM[0] * FS): int(s.CALM[1] * FS)]
    return bool(np.isfinite(r).any()) and float(np.nanstd(r)) > 1e-6


def put(x, c, f):
    """Raw channel with fault f on it; size relative to this patient's own calm stretch."""
    if not sized(x):
        raise ValueError(f"channel {c}: no calm stretch to size a fault on")
    r = x[int(s.CALM[0] * FS): int(s.CALM[1] * FS)]
    return faults.apply(x, f, np.nanmean(r), np.nanstd(r), BANK)


QUALITY = ("kurtosis", "skewness", "qrs band", "baseline band", "template")


def quality(d, win, c):
    """Published signal quality indices of one channel: kurtosis and skewness (Li, Mark & Clifford 2008; skewness is the best single PPG index in
    Elgendi 2016), for ECG the QRS-band share pSQI = P(5-15 Hz)/P(5-40 Hz) and the baseline share basSQI = P(1-40 Hz)/P(0-40 Hz) (Clifford et al.
    2012), and the mean correlation of every beat with the window's average beat (Li & Clifford 2012). NaN where it does not apply."""
    from scipy.signal import welch
    from scipy.stats import kurtosis, skew
    out = np.full(len(QUALITY), np.nan)
    a, b = int(win[0] * FS), min(int(win[1] * FS), len(d["x"]))
    if b - a < 8 * FS or d["nan"][a:b].mean() > 0.2:
        return out
    x = d["x"][a:b] - d["x"][a:b].mean()
    if x.std() < 1e-9:
        return out
    out[0], out[1] = kurtosis(x, fisher=False), skew(x)
    if c < 2:
        f, P = welch(x, FS, nperseg=4 * FS)
        band = lambda lo, hi: P[(f >= lo) & (f < hi)].sum()                # noqa: E731
        out[2], out[3] = band(5, 15) / max(band(5, 40), 1e-12), band(1, 40) / max(band(0, 40), 1e-12)
    t = d["beats"][(d["beats"] >= win[0] + 0.3) & (d["beats"] < win[1] - 0.7)]
    if len(t) >= 3:
        lo, hi = int(0.2 * FS), int((0.4 if c < 2 else 0.6) * FS)
        seg = np.stack([d["y"][int(v * FS) - lo:int(v * FS) + hi] for v in t])
        seg = seg - seg.mean(1, keepdims=True)
        tpl = seg.mean(0)
        den = np.sqrt((seg ** 2).sum(1) * (tpl ** 2).sum())
        out[4] = float(np.mean(np.where(den > 0, seg @ tpl / np.maximum(den, 1e-12), 0.0)))
    return out


def checks(d, win, c):
    """The five inside numbers of the failure study, plus level and largest peak of the raw signal in units of the calm stretch's SD
    (the first five cannot see a constant offset that began before the window; found in E0: bias 0.000 for every method), then the quality indices."""
    v = s.inside(d, win)
    if np.isnan(v).all():
        return np.r_[v, np.nan, np.nan, np.full(len(QUALITY), np.nan)]
    r = d["x"][int(s.CALM[0] * FS): int(s.CALM[1] * FS)]
    if not sized(d["x"]) or d["nan"][int(s.CALM[0] * FS): int(s.CALM[1] * FS)].mean() > 0.2:
        # found after E1: a calm stretch of gaps (filled with the median, so flat) gave SD 1e-9 and levels up to 8e10. Now missing, by the
        # 20% rule that every other inside number already follows.
        return np.r_[v, np.nan, np.nan, quality(d, win, c)]
    x, mid, sd = d["x"][int(win[0] * FS): int(win[1] * FS)], np.median(r), float(np.std(r))       # a gap in the calm stretch: missing, as before
    return np.r_[v, (np.median(x) - mid) / sd, np.log(np.abs(x - np.median(x)).max() / sd + 1e-6), quality(d, win, c)]


def record(job):
    name, true = job
    return build(s.raw4(name), name, true, "e0" + name)


def vtac_record(job):
    """One VTaC alarm (after the freeze): the same steps as for CinC; faults only in the window before the alarm (the bench uses no others)."""
    from caf.data import fresh
    rec, event, true, split, every = job
    out = build(fresh.vtac(rec, event), event, true or every, "e1" + event, whens=("alarm",))      # every: faults on false alarms too (E8)
    out.update(record=rec, event=event, split=split, true=true)
    return out


def vitaldb_record(job):
    """One VitalDB rhythm onset (round 2, plan 7.5; after freeze-2): the same steps as for VTaC; the onset sits at 290 s, so the window before
    300 s holds 6 s before it and 10 s after it. Every event is a real change of the patient."""
    from caf.data import vitaldb
    rec, event, split = job
    out = build(vitaldb.vitaldb(rec, event), event, True, "e1r" + event, whens=("alarm",))
    out.update(record=rec, event=event, split=split, true=True)
    return out


def build(X, name, true, key, whens=("alarm", "calm")):
    """X: the four raw channels (None where missing), 250 Hz, the alarm at 300 s."""
    g = np.random.default_rng(zlib.crc32(key.encode()))
    D = [None if x is None else s.channel(x, c, 240.0) for c, x in enumerate(X)]
    have = [c for c in range(4) if D[c] is not None]
    B = [None if d is None else d["beats"] for d in D]
    dl = np.array([np.nan if B[i] is None or B[j] is None else s.delay(B[i], B[j], s.LAG[i, j]) for i, j in s.PAIRS])
    blank = np.full(len(s.IN) + 2 + len(QUALITY), np.nan)
    ins = lambda D_, w: np.array([blank if d is None else checks(d, w, c) for c, d in enumerate(D_)])            # noqa: E731
    out = dict(record=name, true=bool(true), have=have, calm_rel=np.array([s.relations(B, dl, w) for w in s.CALM_WIN]),
               calm_in=np.array([ins(D, w) for w in s.CALM_WIN]), clean={k: (s.relations(B, dl, w), ins(D, w)) for k, w in s.EVAL.items()}, cases=[])
    if not true:
        return out
    for when in whens:
        a, b = int(s.FAULT[when][0] * FS), int(s.FAULT[when][1] * FS)
        plan, room = [], [c for c in have if sized(X[c])]                 # a channel without a size reference stays, healthy in every case
        for c in room:
            names = list(g.permutation(MENU[c]))
            plan += [((c,), (names[k],), "large" if k < N_LARGE else "small") for k in range(N_LARGE + N_SMALL)]
        if len(room) > 2:
            for _ in range(N_PAIR):
                p = tuple(int(v) for v in g.choice(room, 2, replace=False))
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
    ap.add_argument("--vtac", action="store_true", help="fresh data, after the freeze -> data/proc/vtac/e1_cases.pkl")
    ap.add_argument("--all", action="store_true", help="with --vtac: faults on false alarms too, for E8 -> data/proc/vtac/e8_cases.pkl")
    ap.add_argument("--vitaldb", action="store_true", help="round-2 test set, after freeze-2 -> data/proc/vitaldb/e1r_cases.pkl")
    ar = ap.parse_args()
    if ar.vitaldb:
        from caf.data import fresh, vitaldb
        if not fresh.frozen("freeze-2"):
            raise SystemExit("no tag freeze-2")
        J = [(r["record"], r["event"], r["split"]) for r in vitaldb.vitaldb_index()]
        J = J[: ar.limit] if ar.limit else J
        t0 = time.time()
        with ProcessPoolExecutor(ar.workers, initializer=_init) as ex:
            R = list(ex.map(vitaldb_record, J, chunksize=4))
        p = ROOT / "data" / "proc" / "vitaldb" / ("e1r_cases_smoke.pkl" if ar.limit else "e1r_cases.pkl")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps(R))
        print(f"{len(R)} events, {sum(len(r['cases']) for r in R)} cases, {time.time() - t0:.0f} s -> {p}")
        raise SystemExit
    if ar.vtac:
        from caf.data import fresh
        if not fresh.frozen():
            raise SystemExit("no tag freeze-1")
        J = [(r["record"], r["event"], r["true"], r["split"], ar.all) for r in fresh.vtac_index()]
        J = J[: ar.limit] if ar.limit else J
        t0 = time.time()
        with ProcessPoolExecutor(ar.workers, initializer=_init) as ex:
            R = list(ex.map(vtac_record, J, chunksize=4))
        p = ROOT / "data" / "proc" / "vtac" / (("e8" if ar.all else "e1") + ("_cases_smoke.pkl" if ar.limit else "_cases.pkl"))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(pickle.dumps(R))
        print(f"{len(R)} alarms, {sum(len(r['cases']) for r in R)} cases, {time.time() - t0:.0f} s -> {p}")
        raise SystemExit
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
