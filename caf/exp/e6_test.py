"""E6 (plan 10, written down on 2026-12-31 before any code or run): how small a fault, how fast, and two at once, on DSADS, REALDISP and
multi-mode TEP. Reads data/proc/e6/ (and data/proc/dev2/<set>_r5_* for the repeat check).

(a) level 1 (decides): per set, net right at equal measured false blame = the promise over all of the set's one-sensor cases, VOUCH-3 minus
    the best of B1 to B4 of that set, paired 95% interval from 10,000 resamples of test worlds (seed 0); E6 passes on at least two of three
    sets with Delta >= 0. Shown: Delta per kind and size band; V3's net right at its own promised limit per kind, size and sensor type, and
    the smallest size named half of the time (net right >= 0.5 there and at every larger size of the grid).
(b) shown: V3's time to the first blame in the cases it names right at its promised limit (median, 90th percentile; s or h).
(c) shown, wearables: V3's "named completely" at its promised limit, net of the healthy runs, the same start and the second 20 s later.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e6_test.py   ->  caf/results/e6/e6.txt
                     .venv\\Scripts\\python -I caf\\exp\\e6_test.py --locked   ->  caf/results/e6/e6l.txt (E6L, data/proc/e6l/)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1_test as t  # noqa: E402
import e6  # noqa: E402

OUT = ROOT / "caf" / "results" / "e6" / "e6.txt"
DEV = ROOT / "data" / "proc" / "dev2"
NAME = {"dsads": "DSADS", "realdisp": "REALDISP", "plant": "multi-mode TEP"}
ALPHA = {"dsads": .125, "realdisp": .10, "plant": .10}
UNIT = {"dsads": (2.56, "s"), "realdisp": (2.56, "s"), "plant": (1.0, "h")}
BASE = ["B1 simple checks", "B2 count rule", "B3 PCA + reconstruction", "B4 regression, remove and re-test"]
TYPES = {"dsads": ("acc", "gyro"), "realdisp": ("acc", "gyro"), "plant": ("continuous", "boundary", "analyser")}
B = 10000


def band(kind, size):
    if kind == "noise":
        return "small" if size < 1.5 else "medium and large"
    return "small" if size < 4 else ("medium" if size < 7 else "large")


def files(d):
    fs = [e6.KEEP / f"{a}_e6_{p}_{k}.pkl" for a, _, p, k in e6.jobs(d)]
    return [f for f in fs if f.exists()], len(fs)


def repeat(d, R, fs):
    """V3's false blame on the clean runs against round 5's "V3 check" of the same fold: (equal, differ, missing)."""
    eq = df = miss = 0
    for f, r in zip(fs, R):
        q = DEV / f.name.replace("_e6_", "_r5_")
        if not q.exists():
            miss += 1
            continue
        o = pickle.loads(q.read_bytes())
        n = len(bench.ALPHAS)
        same = np.array_equal(o["world"], r["world"]) and np.array_equal(o["false"]["V3 check", "all"][:n], r["false"]["V3", "all"][:n])
        eq, df = eq + same, df + (not same)
    return eq, df, miss


def main():
    L = [__doc__.splitlines()[0], ""]
    S, P2 = {}, {}
    L.append("Files; the repeat of round 5 (V3's false blame on the clean runs against round 5's \"V3 check\", every fold):")
    for d in e6.SETS:
        fs, n = files(d)
        R = [pickle.loads(f.read_bytes()) for f in fs]
        eq, df, miss = repeat(d, R, fs)
        L.append(f"  {NAME[d]}: {len(fs)} of {n} folds; repeat: {eq} equal, {df} differ, {miss} without round 5's file")
        if len(fs) == n:
            S[d] = bench.stack(R)
            if "pairs" in R[0]:
                P2[d] = {x: np.concatenate([r["pairs"][x] for r in R], 1 if x in ("code", "null") else 0) for x in R[0]["pairs"]}
    L.append("")
    if len(S) < len(e6.SETS):
        L.append("E6: not all folds present; not judged")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return

    g = np.random.default_rng(0)
    idx, passed, best = {}, 0, {}
    L.append("== (a) level 1: net right at equal measured false blame = the promise, all one-sensor cases of the set; VOUCH-3 minus the best "
             "of B1 to B4 [95%, resamples of test worlds] ==")
    for d in e6.SETS:
        o = S[d]
        n = len(np.unique(o["world"]))
        idx[d] = g.integers(0, n, (B, n))
        s = o["meta"][:, 3] == 1
        full = np.arange(n)
        W = {m: t.per_world(o, (m, "all" if m == "V3" else "one"), s) for m in ["V3"] + BASE}
        v = {m: t.value([W[m]], full, ALPHA[d]) for m in W}
        best[d] = max(BASE, key=lambda m: v[m])
        bt = np.array([t.value([W["V3"]], idx[d][b], ALPHA[d]) - t.value([W[best[d]]], idx[d][b], ALPHA[d]) for b in range(B)])
        delta = v["V3"] - v[best[d]]
        lo, hi = np.quantile(bt, [.025, .975])
        passed += delta >= 0
        L.append(f"  {NAME[d]} (promise {ALPHA[d]:g}, {n} test worlds): V3 {v['V3']:.3f}, " + ", ".join(f"{m.split()[0]} {v[m]:.3f}" for m in BASE)
                 + f"; V3 minus {best[d].split()[0]} {delta:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'passes' if delta >= 0 else 'does not pass'}")
    L.append("")

    L.append("== (a) shown: V3 minus the set's best of B1 to B4 per kind and size band, at equal measured false blame = the promise [95%] ==")
    for d in e6.SETS:
        o, n = S[d], idx[d].shape[1]
        kind_, size_ = np.array([x.split()[0] for x in o["fam"]]), np.array([float(x.split()[1]) for x in o["fam"]])
        cells = []
        for kind in e6.GRID:
            for bd in dict.fromkeys(band(kind, x) for x in e6.GRID[kind]):
                s = (kind_ == kind) & np.array([band(kind, x) == bd for x in size_])
                Wv, Wb = t.per_world(o, ("V3", "all"), s), t.per_world(o, (best[d], "one"), s)
                p0 = t.value([Wv], np.arange(n), ALPHA[d]) - t.value([Wb], np.arange(n), ALPHA[d])
                bt = np.array([t.value([Wv], idx[d][b], ALPHA[d]) - t.value([Wb], idx[d][b], ALPHA[d]) for b in range(B)])
                lo, hi = np.quantile(bt, [.025, .975])
                cells.append(f"{kind} {bd} {p0:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        L.append(f"  {NAME[d]} (against {best[d].split()[0]}): " + "; ".join(cells))
    L.append("")

    L.append("== (a) shown: V3's net right at its own promised limit, per kind, size and sensor type (mean over test worlds); the smallest size "
             "named half of the time (net right >= 0.5 there and at every larger size) ==")
    for d in e6.SETS:
        o = S[d]
        ia = bench.ALPHAS.index(ALPHA[d])
        for kind, sizes in e6.GRID.items():
            for ty in TYPES[d]:
                vals = []
                for x in sizes:
                    s = o["fam"] == f"{kind} {x:g} {ty}"
                    vals.append(bench.net(o, ("V3", "all"), ia, s)[1].mean() if s.any() else np.nan)
                ok = [all(v >= 0.5 for v in vals[i:]) for i in range(len(sizes))]
                small = next((sizes[i] for i in range(len(sizes)) if ok[i]), None)
                L.append(f"  {NAME[d]} {kind} {ty}: " + "  ".join(f"{x:g} {v:.2f}" for x, v in zip(sizes, vals))
                         + f" | smallest named half of the time: {'none' if small is None else f'{small:g}'}")
    L.append("")

    L.append("== (b) shown: V3's time from the fault's start to the first blame, cases it names right at its promised limit; median and "
             "90th percentile ==")
    for d in e6.SETS:
        o = S[d]
        ia = bench.ALPHAS.index(ALPHA[d])
        kind_, size_ = np.array([x.split()[0] for x in o["fam"]]), np.array([float(x.split()[1]) for x in o["fam"]])
        code, dl = o["code"]["V3", "all"][ia], o["delay"]["V3", "all"][ia]
        cells = []
        for kind in e6.GRID:
            for bd in dict.fromkeys(band(kind, x) for x in e6.GRID[kind]):
                s = (kind_ == kind) & np.array([band(kind, x) == bd for x in size_]) & ((code == 1) | (code == 2))
                x = dl[s] * UNIT[d][0]
                cells.append(f"{kind} {bd} " + (f"{np.median(x):.1f} / {np.quantile(x, .9):.1f} {UNIT[d][1]} ({s.sum()} cases)" if s.any() else "none named"))
        L.append(f"  {NAME[d]}: " + "; ".join(cells))
    L.append("")

    L.append("== (c) shown, wearables: V3's \"named completely\" at its promised limit, net of the healthy runs, mean over test worlds [95%] ==")
    for d in e6.SETS:
        if d not in P2:
            continue
        q = P2[d]
        ia = bench.ALPHAS.index(ALPHA[d])
        u = np.unique(q["world"])
        out = []
        for v, lab in ((0, "same start"), (1, "second 20 s later")):
            s = q["variant"] == v
            x = (q["code"][ia, s] == 2).astype(float) - (q["null"][ia, s] == 2).astype(float)
            w, pw = bench.by_world(x, q["world"][s])
            assert np.array_equal(w, u)
            bt = pw[idx[d]].mean(1)
            lo, hi = np.quantile(bt, [.025, .975])
            out.append(f"{lab} {pw.mean():.3f} [{lo:.3f}, {hi:.3f}] ({s.sum()} cases)")
        L.append(f"  {NAME[d]}: " + "; ".join(out))
    L.append("")
    L.append(f"E6: {'PASS' if passed >= 2 else 'no pass'}, {passed} of {len(e6.SETS)} sets with VOUCH-3 at least as good as the best of B1 to B4")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


LNAME = {"luo": "Luo 2020", "hydraulic": "hydraulic rig"}
LUNIT = {"luo": (2.56, "s"), "hydraulic": (1.0, "min")}


def locked():
    """E6L (plan 10, written down on 2026-12-31 before the run): E6 on the locked sets Luo 2020 and the hydraulic rig, at the promise 0.10.
    Only the card's numbers, each over all of a set's cases (Pushkar's rule for these sets): no split by kind, size or sensor type."""
    import e1r
    import e6l
    out = OUT.with_name("e6l.txt")
    proc = ROOT / "data" / "proc"
    L = ["E6L (plan 10, written down on 2026-12-31 before the run): E6 on the locked round-2 sets Luo 2020 and the hydraulic rig, eighth "
         "use; every number over all of a set's cases", ""]
    L.append("Files; the repeat of E1R-3 (V3's false blame on the clean runs and the worlds against its \"V3 check\", every fold):")
    S, P2 = {}, {}
    for d in e6l.SETS:
        fs = [e6l.KEEP / f"{d}_e6l_0_{k}.pkl" for k in range(e1r.FOLDS[d])]
        R, eq, df = [], 0, 0
        for f in (f for f in fs if f.exists()):
            r = pickle.loads(f.read_bytes())
            o = pickle.loads((proc / "e1r3" / f.name.replace("_e6l_", "_vouch_")).read_bytes())
            same = np.array_equal(o["world"], r["world"]) and np.array_equal(o["false"]["V3 check", "all"], r["false"]["V3", "all"])
            eq, df = eq + same, df + (not same)
            R.append(r)
        L.append(f"  {LNAME[d]}: {len(R)} of {len(fs)} folds; repeat: {eq} equal, {df} differ")
        if len(R) == len(fs):
            S[d] = bench.stack(R)
            if "pairs" in R[0]:
                P2[d] = {x: np.concatenate([r["pairs"][x] for r in R], 1 if x in ("code", "null") else 0) for x in R[0]["pairs"]}
    L.append("")
    if len(S) < len(e6l.SETS):
        L.append("E6L: not all folds present; not judged")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return

    al, ia = 0.10, bench.ALPHAS.index(0.10)
    g = np.random.default_rng(0)
    idx, passed = {}, 0
    L.append("== (a) level 1: net right at equal measured false blame = the promise 0.10, all one-sensor cases of the set; VOUCH-3 minus the "
             "best of B1 to B4 [95%, resamples of test worlds]; V3's net right at its own promised limit (shown) ==")
    for d in e6l.SETS:
        o = S[d]
        n = len(np.unique(o["world"]))
        idx[d] = g.integers(0, n, (B, n))
        s = o["meta"][:, 3] == 1
        W = {m: t.per_world(o, (m, "all" if m == "V3" else "one"), s) for m in ["V3"] + BASE}
        v = {m: t.value([W[m]], np.arange(n), al) for m in W}
        best = max(BASE, key=lambda m: v[m])
        bt = np.array([t.value([W["V3"]], idx[d][b], al) - t.value([W[best]], idx[d][b], al) for b in range(B)])
        delta = v["V3"] - v[best]
        lo, hi = np.quantile(bt, [.025, .975])
        passed += delta >= 0
        lim = bench.net(o, ("V3", "all"), ia, s)[1].mean()
        L.append(f"  {LNAME[d]} ({n} test worlds, {s.sum()} cases): V3 {v['V3']:.3f}, " + ", ".join(f"{m.split()[0]} {v[m]:.3f}" for m in BASE)
                 + f"; V3 minus {best.split()[0]} {delta:+.3f} [{lo:+.3f}, {hi:+.3f}] -> {'passes' if delta >= 0 else 'does not pass'}"
                 + f"; V3 at its promised limit {lim:.3f}")
    L.append("")

    L.append("== (b) shown: V3's time from the fault's start to the first blame, all one-sensor cases it names right at its promised limit; "
             "median and 90th percentile ==")
    for d in e6l.SETS:
        o = S[d]
        code, dl = o["code"]["V3", "all"][ia], o["delay"]["V3", "all"][ia]
        s = (o["meta"][:, 3] == 1) & ((code == 1) | (code == 2))
        x = dl[s] * LUNIT[d][0]
        L.append(f"  {LNAME[d]}: " + (f"{np.median(x):.1f} / {np.quantile(x, .9):.1f} {LUNIT[d][1]} ({s.sum()} cases)" if s.any() else "none named"))
    L.append("")

    L.append("== (c) shown, Luo 2020: V3's \"named completely\" at its promised limit, net of the healthy runs, mean over test worlds [95%] ==")
    for d in e6l.SETS:
        if d not in P2:
            continue
        q = P2[d]
        u = np.unique(q["world"])
        res = []
        for v_, lab in ((0, "same start"), (1, "second 20 s later")):
            s = q["variant"] == v_
            x = (q["code"][ia, s] == 2).astype(float) - (q["null"][ia, s] == 2).astype(float)
            w, pw = bench.by_world(x, q["world"][s])
            assert np.array_equal(w, u)
            bt = pw[idx[d]].mean(1)
            lo, hi = np.quantile(bt, [.025, .975])
            res.append(f"{lab} {pw.mean():.3f} [{lo:.3f}, {hi:.3f}] ({s.sum()} cases)")
        L.append(f"  {LNAME[d]}: " + "; ".join(res))
    L.append("")
    L.append(f"E6L: {'PASS' if passed >= 2 else 'no pass'}, {passed} of {len(e6l.SETS)} sets with VOUCH-3 at least as good as the best of B1 "
             "to B4")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    locked() if "--locked" in sys.argv[1:] else main()
