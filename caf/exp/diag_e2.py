"""E2 diagnosis (plan 10, E2; written down on 2026-12-26 before it ran): where VOUCH-3 loses the faults of HuGaDB and LBNL. Both sets are
examined here after E2, on its definitions; 3W and the locked sets of plan 7.5 are not read. Nothing here changes the method.

    hugadb  per fold (the test person): VOUCH-3 rebuilt as caf/diag.Diag (every left-out fit kept apart); per recording the stage numbers
            (the alarms of caf/diag.py, the unit that stands out, the gate, VOUCH-3 with one fit and with every fit), VOUCH's scaled errors
            per unit; H1: the part, unit and inside check behind every healthy left-out peak, and the promised limit
    lbnl    per fold: the same per day; H4: the partners of every relation and each relation's error per day, also on the healthy left-out
            days; H5: the supply-air temperature's score against the promised limit
    stats   H1 to H3: per HuGaDB recording and unit, VOUCH's own numbers (before any relation) and raw statistics of the gyroscope and the
            accelerometer; LBNL readings in their own units per case
    b5      HuGaDB, B5 (seed 0) with the error of every signal kept, all 11 folds (GPU)
Every fold first checks that its VOUCH-3 equals E2's outcome file of that fold (data/proc/e2/<data>_vouch_<k>.pkl).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\diag_e2.py <hugadb|lbnl|stats|b5> [--procs 3]   -> data/proc/diag_e2/ (not in git)
Tables: caf/exp/diag_e2_test.py -> caf/results/e2/diag_e2.txt
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import core, diag, recipe  # noqa: E402
import e2  # noqa: E402

KEEP, E2DIR = ROOT / "data" / "proc" / "diag_e2", ROOT / "data" / "proc" / "e2"
FIELD = {"hugadb": "hugadb", "lbnl": "plant"}
NFOLD = {"hugadb": 11, "lbnl": 3}


def parts_ev(f, b):
    """One fit on batch b: evidence of every part before the wait (P, N, T, M), the combined evidence B (N, T, M), the score S = Fit.score
    (checked), and every part's scaled errors (N, T, columns)."""
    fd, opt = f.fd, f.opt
    assert opt.combine == "fisher" and not opt.cusum and not opt.context
    R, raws, ev, zs, shape = fd.errors(f.model, b), [], [], [], None
    for p in f.parts:
        x = core.prepare(R[p.kind], p.n, p.kind in fd.onesided)
        z = core.scaled(x, p.s)
        shape = x.shape[:2]
        raw = p.raw(z, opt)[0]
        raws.append(raw)
        e = p.evidence(raw)
        ev.append((e if p.w == 1.0 else p.w * e).reshape(*shape, -1))
        zs.append(z.reshape(*shape, -1))
    B = core.combine(f.parts, raws, opt).reshape(*shape, -1)
    S = core.hold(B, opt.wait)
    return np.stack(ev), B, S, zs


def behind_peaks(v, data_of, ncheck=None):
    """H1: for every healthy run of every left-out world (with the fit that never saw it), the run's peak, the unit that sets it, the part
    with the largest evidence at the window that binds the wait, that part's share of the evidence, and for an "inside" part the check with
    the largest scaled error of that unit (ncheck checks per unit)."""
    fd, wait, out = v.fd, v.opt.wait, []
    for i, (f, w) in enumerate(zip(v.fits, v.worlds)):
        ev, B, S, zs = parts_ev(f, data_of(w))
        pk = S.max((1, 2))
        assert np.array_equal(pk, v.peaks[i]), "the left-out peaks differ from core.Vouch's"
        for n in range(len(S)):
            t, m = np.unravel_index(S[n].argmax(), S[n].shape)
            a = max(0, t - wait)
            tb = a + int(B[n, a:t + 1, m].argmin())
            c = ev[:, n, tb, m]
            p = int(c.argmax())
            part = f.parts[p]
            chk = -1
            if part.kind == "inside" and ncheck:
                chk = int(np.nanargmax(zs[p][n, tb, m * ncheck:(m + 1) * ncheck]))
            out.append((w, n, float(pk[n]), int(m), part.kind, int(part.n), float(c[p] / max(c.sum(), 1e-300)), chk))
    return out


def stage_numbers(v, b, nb=None):
    """Per run: VOUCH-3 peaks per unit with every fit (the method) and with one fit, the gate (score > 0 anywhere), the largest alarm and
    stand-out alarm under the method's rule and the unit that stands out; the scaled errors of the one fit (z of every part, kept as the
    largest |z| of each unit's columns per window, then the 95% quantile over the run's usable windows)."""
    one = diag.look(v.one, b)
    per = [diag.look(f, b) for f in v.fits]
    S = np.min([x[0] for x in per], 0)
    A = np.min([x[1] for x in per], 0)
    Ac = np.min([x[2] for x in per], 0)
    out = dict(peak_all=S.max(1), peak_one=one[0].max(1), gate=(S > 0).any(1), alarm=A.max((1, 2)), contrast=Ac.max((1, 2)),
               standout=Ac.max(1).argmax(-1), standout_v=Ac.max(1).max(-1))
    _, _, S1, zs = parts_ev(v.one, b)
    assert np.array_equal(S1, one[0])
    ok, M = b["ok"], v.fd.M
    z95 = {}
    for p, z in zip(v.one.parts, zs):
        if p.n != 1 or p.kind == "joint":                                   # joint columns belong to no single unit
            continue
        if nb is not None:                                                  # plant: the raw scaled errors of the chosen kinds
            if p.kind in nb:
                z95[p.kind] = z
            continue
        u = np.abs(z).reshape(*z.shape[:2], M, z.shape[-1] // M)            # columns are unit-major
        u = np.where(np.isfinite(u), u, -np.inf).max(-1)
        u = np.where(ok[..., None] & np.isfinite(u), u, np.nan)
        with np.errstate(all="ignore"):
            z95[p.kind] = np.nanquantile(u, .95, axis=1)                    # (N, M)
    out["z95"] = z95
    return out


def alarm_peaks(v, data_of):
    """Healthy peaks of the two alarms per left-out world (the fit that never saw it): their own cut grids, as caf/exp/diag4.py."""
    L = [diag.look(f, data_of(w)) for f, w in zip(v.fits, v.worlds)]
    return [x[1].max((1, 2)) for x in L], [x[2].max((1, 2)) for x in L]


def same_as_e2(data, k, peak):
    r = pickle.loads((E2DIR / f"{data}_vouch_{k}.pkl").read_bytes())
    if not np.array_equal(r["peak"]["VOUCH", "all"], peak):
        raise SystemExit(f"{data} fold {k}: VOUCH-3 here differs from E2's outcome file; stop")
    return r


def job_hugadb(k):
    p = KEEP / f"hugadb_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), e2.get("hugadb", False, True)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    o, fd.nrel = recipe.V3["hugadb"]
    v = diag.Diag(fd, tr, o)
    names, kind, lab = B.tests(k)
    b = B.batch(names)
    out = stage_numbers(v, b)
    same_as_e2("hugadb", k, out["peak_all"])
    from caf.fields import imu
    out["alarm_peaks"], out["contrast_peaks"] = alarm_peaks(v, lambda w: fd.data[w])
    out |= dict(names=np.array(names), kind=kind, label=lab, world=k, limit=core.limit(v.peaks, 0.10), peaks=v.peaks,
                behind=behind_peaks(v, lambda w: fd.data[w], len(imu.CHECKS)), kinds=[(q.kind, q.n) for q in v.one.parts])
    p.write_bytes(pickle.dumps(out))
    return f"{p.name}: {len(names)} recordings, {time.time() - t0:.0f} s"


def job_lbnl(k):
    p = KEEP / f"lbnl_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), e2.get("lbnl", False, True)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    o, fd.nrel = recipe.V3["plant"]
    v = diag.Diag(fd, tr, o)
    i, kind, world = B.tests(k)
    b = B.P.batch(i)
    out = stage_numbers(v, b, nb=("between",))
    same_as_e2("lbnl", k, out["peak_all"])
    J = B.J
    zb = out["z95"].pop("between")                                          # (N, T, 2J): level and spread relation of every sensor

    def day(z, ok):
        a = np.abs(np.where(ok[..., None], z, np.nan))
        with np.errstate(all="ignore"):
            return np.nanmedian(a, 1), np.nanmax(a, 1)
    out["zmed"], out["zmax"] = day(zb, b["ok"])
    healthy = []
    for f, w in zip(v.fits, v.worlds):                                      # the same relation errors on the healthy left-out days
        _, _, _, zs = parts_ev(f, fd.data[w])
        z = next(z for q, z in zip(f.parts, zs) if q.kind == "between" and q.n == 1)
        healthy.append((w, *day(z, fd.data[w]["ok"]), fd.data[w]["ok"].sum(1)))
    D = v.one.model[0]
    out["alarm_peaks"], out["contrast_peaks"] = alarm_peaks(v, lambda w: fd.data[w])
    out |= dict(kind=kind, world=world, ok=b["ok"].sum(1), fold=k, limit=core.limit(v.peaks, 0.10), peaks=v.peaks, healthy=healthy,
                partners=[np.flatnonzero(d[1, :-1]) for d in D], coef=[d[1] for d in D], V=B.P.V, J=J,
                behind=behind_peaks(v, lambda w: fd.data[w]), kinds=[(q.kind, q.n) for q in v.one.parts])
    p.write_bytes(pickle.dumps(out))
    return f"{p.name}: {len(i)} days, {time.time() - t0:.0f} s"


def stats():
    """Fold-free numbers: every HuGaDB recording and unit (VOUCH's own numbers before any relation, raw statistics), LBNL readings per case."""
    from caf.data import fresh
    from caf.bench_fresh import LbnlBench
    p = KEEP / "stats.pkl"
    if p.exists():
        return "stats.pkl exists"
    t0, B = time.time(), e2.get("hugadb", False, True)
    fa, fg = (np.asarray(fresh.HUGADB["full"], float) * 0.98)
    rows = []
    for n, r in B.rec.items():
        X, cp = r["X"], B._copies(n)
        act = re.search(r"HuGaDB_v1_(\w+?)_\d\d_\d\d\.txt", n)[1]
        E = [np.log(np.sqrt((X[:, m, 3:6] ** 2).sum(1)) + 0.02) for m in range(B.M)]
        L = B.L
        nw = len(X) // L
        Ew = np.array([e[: nw * L].reshape(nw, L).mean(1) for e in E])     # window log rotation energy per unit
        for m in range(B.M):
            f, ins, ok = r["F"][m]
            g, a = np.asarray(X[:, m, 3:6], float), np.asarray(X[:, m, :3], float)
            d = np.diff(g, axis=0)
            with np.errstate(all="ignore"):
                sd = np.nanstd(g, 0)
                rough = np.nanvar(d, 0) / np.maximum(np.nanvar(g, 0), 1e-12)
                others = np.delete(Ew, m, 0).mean(0)
                cor = np.corrcoef(Ew[m], others)[0, 1] if nw > 2 and Ew[m].std() > 0 and others.std() > 0 else np.nan
            raw = dict(g_sd_min=sd.min(), g_sd_max=sd.max(), g_flat=float((d == 0).mean(0).max()) if len(d) else np.nan,
                       g_sat=float((np.abs(g) >= fg).any(1).mean()), g_rough_max=rough.max(), g_rough_min=rough.min(),
                       g_nan=float(np.isnan(g).any(1).mean()), g_sync=cor, a_full=float((np.abs(a) >= fa).any(1).mean()))
            own = {}
            okw = ok.astype(bool)
            for nm, M_ in (("between", f), ("inside", ins), ("copy", cp[:, m])):
                x = M_[okw] if okw.any() else np.full((1, M_.shape[1]), np.nan)
                with np.errstate(all="ignore"):
                    for c in range(x.shape[1]):
                        own[f"{nm}{c}_med"], own[f"{nm}{c}_p95"] = np.nanmedian(x[:, c]), np.nanquantile(x[:, c], .95)
            rows.append(dict(name=n, person=r["person"], kind=r["kind"], activity=act, unit=m, label=int(r["label"][m]), raw=raw, own=own))
    lb = {}
    cases = ["AHU"] + [f"{k}_{v}" for k, vs in LbnlBench.KINDS.items() for v in vs] + list(LbnlBench.BIAS)
    names = fresh.LBNL["sensors"] + fresh.LBNL["inputs"]
    ix = {s: names.index(s) for s in ("SA_TEMP", "SA_TEMPSPT", "CHWC_VLV_DM", "MA_TEMP", "OA_TEMP")}
    zt = [names.index(s) for s in names if s.startswith("ZONE_TEMP")]
    import zipfile
    files = zipfile.ZipFile(fresh.RAW / "lbnl" / "sdahu.zip").namelist()
    for c in cases:
        fn = [x for x in files if x in (f"LBNL_FDD_Dataset_SDAHU/{c}_annual.csv", f"LBNL_FDD_Dataset_SDAHU/{c}_annual_short.csv")][0]
        x, on, _ = fresh.lbnl(fn)
        x = x[on]
        lb[c] = dict(sa_minus_spt=float(np.mean(x[:, ix["SA_TEMP"]] - x[:, ix["SA_TEMPSPT"]])), sa=float(np.mean(x[:, ix["SA_TEMP"]])),
                     valve=float(np.mean(x[:, ix["CHWC_VLV_DM"]])), ma=float(np.mean(x[:, ix["MA_TEMP"]])), zone=float(np.mean(x[:, zt])),
                     minutes=int(on.sum()))
    p.write_bytes(pickle.dumps(dict(hugadb=rows, lbnl=lb, units=fresh.HUGADB["units"])))
    return f"stats.pkl: {len(rows)} unit recordings, {len(lb)} LBNL cases, {time.time() - t0:.0f} s"


def job_b5(k):
    """B5 seed 0 refitted on the fold's training people (as bench.Method's one fit), the error of every signal kept: (runs, signals) peaks."""
    import torch
    from caf.baselines import learned as ln
    p = KEEP / f"b5_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), e2.get("hugadb", True, False)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    base = ln.UnivarAE(0)
    m = base.fit(fd, tr)
    names, _, _ = B.tests(k)
    b = B.batch(names)
    r = torch.tensor(np.nan_to_num(b["raw"]), dtype=torch.float32, device=ln.DEV)
    e = np.maximum((ln.moving(base._err(m[0], r), 10) - m[1]) / m[2], 0)
    N, S, C = e.shape
    w = e[:, : S // fd.spw * fd.spw].reshape(N, -1, fd.spw, C).mean(2)[:, fd.skip:]
    unit = np.stack([w[..., fd.raw_owner == u].max(-1) for u in range(fd.M)], -1)
    assert np.allclose(unit, ln.to_windows(fd, e))
    ok = b["ok"][..., None]                                                 # as bench.Method._s: unjudged windows 0, then the wait
    unit = core.hold(np.where(ok, unit, 0.0), 2)
    sig = core.hold(np.where(ok, w, 0.0), 2)
    e2b = pickle.loads((E2DIR / f"hugadb_learned_{k}.pkl").read_bytes())["peak"]["B5 autoencoder per sensor s0", "one"]
    p.write_bytes(pickle.dumps(dict(names=np.array(names), sig=sig.max(1), unit=unit.max(1), owner=fd.raw_owner, world=k,
                                    e2_max_rel=float(np.max(np.abs(unit.max(1) - e2b) / np.maximum(np.abs(e2b), 1e-9))))))
    return f"{p.name}: {N} recordings, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("hugadb", "lbnl", "stats", "b5"))
    ap.add_argument("--procs", type=int, default=3)
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen() and fresh.frozen("freeze-3")):
        raise SystemExit("no tag freeze-1 or freeze-3")
    KEEP.mkdir(parents=True, exist_ok=True)
    if ar.what == "stats":
        print(stats(), flush=True)
        raise SystemExit(0)
    fn = {"hugadb": job_hugadb, "lbnl": job_lbnl, "b5": job_b5}[ar.what]
    J = list(range(NFOLD["lbnl" if ar.what == "lbnl" else "hugadb"]))
    if ar.procs == 1:
        for j in J:
            print(fn(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(fn, J):
                print(x, flush=True)
