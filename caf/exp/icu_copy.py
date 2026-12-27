"""R4-A (plan 5.13) for the ICU: adds the copy evidence of every channel to an existing case file and changes nothing else in it.

For every record, r["copy"] = {"alarm": (4,)}: the copy check (caf/fields/copycheck.py) of the clean alarm window [284, 300) s, the past being
the record before it; for every case with when == "alarm", c["copy"] = (4,): the same after its stored faults are put back on its channels
(icu_cases.put, deterministic from the stored fault dicts; ECG noise from the NSTDB bank). Signal = the raw channel with gaps filled by the
channel's median (study_icu.channel's d["x"]); 250 Hz, L = 16 s, so blocks of 125 samples; the four channels synchronise; a missing channel
(or one that ends before 300 s) gets NaN.

--stress (CinC, report 3 of plan 5.13): the records of e0_cases_copy.pkl with their clean parts and copy numbers, but as cases only one large
fault per form (replay, replay_noise, replay_gain) on every channel with room, drawn as icu_cases.build draws the alarm window's cases from a
seed of their own ("r4s" + record), with rel, ins and copy as for any case -> e0_stress_copy.pkl. No outcome is computed here.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\icu_copy.py cinc [--workers 8] [--limit 8] [--stress]
        data/proc/cinc2015/e0_cases.pkl -> e0_cases_copy.pkl;  vtac: data/proc/vtac/e1_cases.pkl -> e1_cases_copy.pkl;
        vtac8: data/proc/vtac/e8_cases.pkl -> e8_cases_copy.pkl (E8)
        vitaldb (a locked test set): refused unless the tag freeze-3 exists.
(-I: the CinC, VTaC and NSTDB files are untrusted downloads.)
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

import icu_cases  # noqa: E402
from caf.data import faults  # noqa: E402
from caf.fields import copycheck  # noqa: E402

FS = icu_cases.FS
L, T0 = 16 * FS, 284 * FS                                                   # the decision window [284, 300) s
OWNER = np.arange(4)
FILES = {"cinc": ("cinc2015", "e0_cases"), "vtac": ("vtac", "e1_cases"), "vitaldb": ("vitaldb", "e1r_cases"),
         "vtac8": ("vtac", "e8_cases")}                                     # E8 (plan 10): VTaC with faults on false alarms too
FORMS = ("replay", "replay_noise", "replay_gain")                           # report 3 of plan 5.13; the last two are in no menu


def signal(x):
    """The raw channel as study_icu.channel keeps it (d["x"]): gaps filled with the channel's median, cut after the decision window."""
    if x is None:
        return None
    x = np.asarray(x, float)
    nan = np.isnan(x)
    z = np.where(nan, np.nanmedian(x) if not nan.all() else 0.0, x)
    return z[:T0 + L] if len(z) >= T0 + L else None


def copies(X, cases):
    """X: the four raw channels (None where missing), 250 Hz, the alarm at 300 s. cases: [(sensors, faults)] put on X one case at a time.
    Returns the clean evidence (4,) and one (4,) per case; only the broken channels are searched again, all four synchronise again."""
    S = [signal(x) for x in X]
    if all(s is None for s in S):                                           # an event without data (VitalDB has one, left out of its test)
        return np.full(4, np.nan), [np.full(4, np.nan) for _ in cases]
    st = [None if s is None else copycheck.search(s, L, [T0]) for s in S]
    clean = copycheck.evidence(S, OWNER, L, [T0], st)[0]
    return clean, [changed(S, st, {c: icu_cases.put(X[c], c, f) for c, f in zip(sensors, fs_)}) for sensors, fs_ in cases]


def changed(S, st, Y):
    """Evidence (4,) with the raw channels Y = {channel: samples} in place of the clean signals S (search results st): only they are searched
    again, all four synchronise again."""
    S2, st2 = list(S), list(st)
    for c, y in Y.items():
        S2[c] = signal(y)
        st2[c] = None if S2[c] is None else copycheck.search(S2[c], L, [T0])
    return copycheck.evidence(S2, OWNER, L, [T0], st2)[0]


def raw(data, key):
    if data == "cinc":
        import study_icu
        return study_icu.raw4(key)
    if data in ("vtac", "vtac8"):
        from caf.data import fresh
        return fresh.vtac(*key)
    from caf.data import fresh, vitaldb
    if not fresh.frozen("freeze-3"):                                        # checked again in every worker
        raise SystemExit("VitalDB is a locked test set: no tag freeze-3 (plan 5.13)")
    return vitaldb.vitaldb(*key)


def job(a):
    n, data, key, cases = a
    clean, out = copies(raw(data, key), [(s, f) for _, s, f in cases])
    return n, clean, {j: v for (j, _, _), v in zip(cases, out)}


def stress(a):
    """Stress cases of one true-alarm CinC record (report 3, plan 5.13): on every channel with room (icu_cases.build's `room`) one large
    fault per form, drawn as build draws the alarm window's cases (a = 276 s, b = 300 s cut to the channel, win = ramp = 16 s, lag at least
    60 s) from a seed of their own; rel and ins exactly as build computes them for a case, and the copy evidence. First checks that the clean
    alarm window, its relations, inside numbers and copy evidence, comes out exactly as stored, so the stress cases sit on the same record."""
    n, name, (rel0, ins0), copy0 = a
    s = icu_cases.s
    X = s.raw4(name)
    D = [None if x is None else s.channel(x, c, 240.0) for c, x in enumerate(X)]
    B = [None if d is None else d["beats"] for d in D]
    dl = np.array([np.nan if B[i] is None or B[j] is None else s.delay(B[i], B[j], s.LAG[i, j]) for i, j in s.PAIRS])
    blank = np.full(len(s.IN) + 2 + len(icu_cases.QUALITY), np.nan)
    ins = lambda D_, w: np.array([blank if d is None else icu_cases.checks(d, w, c) for c, d in enumerate(D_)])   # noqa: E731
    win, (fa, fb) = s.EVAL["alarm"], s.FAULT["alarm"]
    S = [signal(x) for x in X]
    st = [None if v is None else copycheck.search(v, L, [T0]) for v in S]
    if not (same(s.relations(B, dl, win), rel0) and same(ins(D, win), ins0) and same(copycheck.evidence(S, OWNER, L, [T0], st)[0], copy0)):
        raise ValueError(f"{name}: the clean alarm window does not come out as stored")
    g = np.random.default_rng(zlib.crc32(("r4s" + name).encode()))
    out = []
    for c in [c for c in range(4) if D[c] is not None and icu_cases.sized(X[c])]:
        m = len(X[c])
        for form in FORMS:
            f = faults.draw(form, g, "large", int(fa * FS), min(int(fb * FS), m), m, FS, win=16 * FS, ramp=16 * FS, min_lag=60 * FS)
            if f is None:                                                   # cannot be placed: no such case
                continue
            y = icu_cases.put(X[c], c, f)
            D2 = list(D)
            D2[c] = s.channel(y, c, fa)
            B2 = [None if d is None else d["beats"] for d in D2]
            out.append(dict(when="alarm", sensors=(c,), names=(form,), size="large", faults=[f], rel=s.relations(B2, dl, win), ins=ins(D2, win),
                            copy=changed(S, st, {c: y})))
    return n, out


def same(a, b):
    """Deep equality, NaN equal to NaN."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray):
        return (isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype
                and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc")))
    if isinstance(a, float) and np.isnan(a):
        return isinstance(b, float) and np.isnan(b)
    return bool(a == b)


def unchanged(R, R0):
    """Every key and value of the original file is still there and equal; the only new keys are r["copy"] and c["copy"] of alarm cases."""
    assert len(R) == len(R0)
    for r, r0 in zip(R, R0):
        assert set(r) == set(r0) | {"copy"}, set(r) ^ set(r0)
        for key, v in r0.items():
            if key != "cases":
                assert same(r[key], v), (r0.get("record"), key)
        assert len(r["cases"]) == len(r0["cases"])
        for c, c0 in zip(r["cases"], r0["cases"]):
            assert set(c) == set(c0) | ({"copy"} if c0["when"] == "alarm" else set()), (r0.get("record"), set(c) ^ set(c0))
            assert all(same(c[key], v) for key, v in c0.items()), r0.get("record")


def report(R):
    """Copy evidence of the broken channel(s), replay against the other faults, and of the clean alarms."""
    clean = np.concatenate([r["copy"]["alarm"] for r in R])
    print(f"clean alarm windows, every present channel: median {np.nanmedian(clean):.3f}, 99% {np.nanquantile(clean, .99):.3f}, "
          f"max {np.nanmax(clean):.3f}, at the cap {np.mean(clean[np.isfinite(clean)] >= copycheck.CAP - 1e-9):.4f}")
    rows = [(n, "+".join(c["names"]), c["size"], np.asarray(c["copy"])[list(c["sensors"])]) for r in R for n in [r.get("record")]
            for c in r["cases"] if "copy" in c]
    for fam in sorted({f for _, f, _, _ in rows}):
        v = np.concatenate([x for _, f, _, x in rows if f == fam])
        print(f"  {fam:22s} n {len(v):5d}  broken channel: median {np.nanmedian(v):6.3f}  share >= 3 {np.nanmean(v >= 3):.3f}  "
              f"at the cap {np.nanmean(v >= copycheck.CAP - 1e-9):.3f}")
    shown = 0
    for r in R:
        c = [x for x in r["cases"] if "copy" in x]
        if not any("replay" in x["names"] for x in c):
            continue
        print(f"  record {r.get('event', r.get('record'))}: clean {np.round(r['copy']['alarm'], 3).tolist()}; "
              + "; ".join(f"{'+'.join(x['names'])} on {list(x['sensors'])}: {np.round(x['copy'], 3).tolist()}" for x in c[:7]))
        shown += 1
        if shown == 4:
            break


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(FILES))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="first records only, written to *_smoke.pkl")
    ap.add_argument("--stress", action="store_true", help="CinC stress cases of report 3 (plan 5.13) -> e0_stress_copy.pkl")
    ar = ap.parse_args()
    if ar.data == "vitaldb":
        from caf.data import fresh
        if not fresh.frozen("freeze-3"):
            raise SystemExit("VitalDB is a locked test set: no tag freeze-3 (plan 5.13)")
    if ar.data in ("vtac", "vtac8"):
        from caf.data import fresh
        if not fresh.frozen():
            raise SystemExit("no tag freeze-1")
    if ar.stress:
        if ar.data != "cinc":
            raise SystemExit("--stress is for CinC only (plan 5.13, report 3)")
        src = ROOT / "data" / "proc" / "cinc2015" / "e0_cases_copy.pkl"
        dst = src.with_name(f"e0_stress_copy{'_smoke' if ar.limit else ''}.pkl")
        R, R0 = pickle.loads(src.read_bytes()), pickle.loads(src.read_bytes())  # our own cache, with copy numbers; R0 for the check
        if ar.limit:
            R, R0 = R[: ar.limit], R0[: ar.limit]
        J = [(n, r["record"], r["clean"]["alarm"], r["copy"]["alarm"]) for n, r in enumerate(R) if r["true"]]
        t0 = time.time()
        if ar.workers == 1:
            icu_cases._init()
            out = [stress(a) for a in J]
        else:
            with ProcessPoolExecutor(ar.workers, initializer=icu_cases._init) as ex:
                out = list(ex.map(stress, J, chunksize=2))
        for r in R:
            r["cases"] = []
        for n, cs in out:
            R[n]["cases"] = cs
        for r, r0 in zip(R, R0):                                            # everything but the cases as in e0_cases_copy.pkl
            assert set(r) == set(r0) and all(same(r[key], v) for key, v in r0.items() if key != "cases"), r0["record"]
        dst.write_bytes(pickle.dumps(R))
        C = [c for r in R for c in r["cases"]]
        print(f"{len(R)} records, {len(J)} true alarms, {len(C)} stress cases, {time.time() - t0:.0f} s with {ar.workers} workers -> {dst}")
        for form in FORMS:
            v = np.array([c["copy"][c["sensors"][0]] for c in C if c["names"][0] == form])
            per = [sum(1 for c in C if c["names"][0] == form and c["sensors"][0] == ch) for ch in range(4)]
            print(f"  {form:12s} {len(v):4d} cases (channels {per}); copy of the broken channel: median {np.nanmedian(v):.3f}, "
                  f"share >= 3 {np.nanmean(v >= 3):.3f}, at the cap {np.nanmean(v >= copycheck.CAP - 1e-9):.3f}")
        raise SystemExit
    folder, stem = FILES[ar.data]
    src = ROOT / "data" / "proc" / folder / f"{stem}.pkl"
    dst = src.with_name(f"{stem}_copy{'_smoke' if ar.limit else ''}.pkl")
    R, R0 = pickle.loads(src.read_bytes()), pickle.loads(src.read_bytes())  # our own caches; R0 stays as read, for the check
    if ar.limit:
        R, R0 = R[: ar.limit], R0[: ar.limit]
    J = [(n, ar.data, r["record"] if ar.data == "cinc" else (r["record"], r["event"]),
          [(j, tuple(c["sensors"]), c["faults"]) for j, c in enumerate(r["cases"]) if c["when"] == "alarm"]) for n, r in enumerate(R)]
    t0 = time.time()
    if ar.workers == 1:
        icu_cases._init()
        out = [job(a) for a in J]
    else:
        with ProcessPoolExecutor(ar.workers, initializer=icu_cases._init) as ex:
            out = list(ex.map(job, J, chunksize=4))
    for n, clean, cs in out:
        R[n]["copy"] = {"alarm": clean}
        for j, v in cs.items():
            R[n]["cases"][j]["copy"] = v
    unchanged(R, R0)
    dst.write_bytes(pickle.dumps(R))
    print(f"{len(R)} records, {sum(len(c) for _, _, c in out)} alarm cases, {time.time() - t0:.0f} s with {ar.workers} workers -> {dst}")
    report(R)
