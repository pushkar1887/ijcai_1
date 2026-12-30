"""E5 (plan 10, written down on 2026-12-30 before any code or run): which parts of VOUCH-3 matter, on the seven development sets.

Reads data/proc/dev2/<set>_e5_* (VOUCH-3 "V3" and one part removed per arm, the same cases), <set>_r4a_* (the copy check: round 4's
"R4A copy" against its "V2 check", the same cases), <set>_r5_* (the repeat check) and data/proc/e5/ (fewer IMUs on DSADS).
Measure: E1's net right at equal measured false blame = the set's promise (caf/exp/e1_test.py), one broken sensor, large, stuck left out;
for pairs and recheck also on two broken sensors, counting only both and only both named. Delta = V3 minus V3 without the part; paired
95% intervals from 10,000 resamples of test worlds (seed 0), the worlds of every set resampled at once for a part's mean over its sets.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e5_test.py   ->  caf/results/e5/e5.txt
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import dev2  # noqa: E402
import e1_test as t  # noqa: E402
import e5  # noqa: E402

OUT = ROOT / "caf" / "results" / "e5" / "e5.txt"
DEV = ROOT / "data" / "proc" / "dev2"
SETS = ("dsads", "realdisp", "pamap2", "tep", "plant", "cinc", "vtac")
NAME = {"dsads": "DSADS", "realdisp": "REALDISP", "pamap2": "PAMAP2", "tep": "TEP", "plant": "multi-mode TEP", "cinc": "CinC", "vtac": "VTaC"}
ALPHA = {"dsads": .125, "realdisp": .10, "pamap2": .125, "tep": .125, "plant": .10, "cinc": .125, "vtac": .10}
B = 10000
PARTS = ["no scale by worlds", "no gate", "no inside checks", "no between relations", "no joint relation", "copy", "no boundary rule",
         "no spread relations", "no longer windows", "no waiting", "no pairs", "no recheck", "no pooled scales", "no evidence sum", "agreement"]
LABEL = {"copy": "copy check", "agreement": "agreement of the left-out fits"}
TWO = ("no pairs", "no recheck")


def files(d, what):
    fs = [DEV / f"{a}_{w}_{p}_{k}.pkl" for a, w, p, k in dev2.jobs(d, what)]
    return [f for f in fs if f.exists()], len(fs)


def load(d, what):
    fs, n = files(d, what)
    return bench.stack([pickle.loads(f.read_bytes()) for f in fs]) if len(fs) == n else None


def per_world2(o, q, s):
    """As e1_test.per_world, counting only both and only both named (outcome 2) on the selected cases."""
    u = np.unique(o["world"])
    F = np.array([bench.by_world(f.astype(float), o["world"])[1] for f in o["false"][q]])
    N = np.full((len(F), len(u)), np.nan)
    for i in range(len(F)):
        w, v = bench.by_world((o["code"][q][i, s] == 2).astype(float) - (o["null"][q][i, s] == 2).astype(float), o["meta"][s, 0])
        N[i, np.searchsorted(u, w)] = v
    return F, N


def repeat(d):
    """V3 of e5 against round 5's "V3 check", fold by fold: (equal, differ, missing)."""
    eq = df = miss = 0
    for f in files(d, "e5")[0]:
        r = f.with_name(f.name.replace("_e5_", "_r5_"))
        if not r.exists():
            miss += 1
            continue
        a, b = pickle.loads(f.read_bytes()), pickle.loads(r.read_bytes())
        u = "one" if dev2.FIELD[d] == "icu" else "all"
        same = all(np.array_equal(a[x]["V3", u], b[x]["V3 check", u]) for x in ("code", "null", "delay", "false"))
        same &= np.array_equal(a["meta"], b["meta"]) and list(a["fam"]) == list(b["fam"])
        eq, df = eq + same, df + (not same)
    return eq, df, miss


def main():
    L = [__doc__.splitlines()[0], ""]
    S, R4 = {}, {}
    L.append("Files; the repeat of round 5 (V3 against round 5's \"V3 check\", every fold); round 4's cases for the copy check:")
    for d in SETS:
        fs, n = files(d, "e5")
        eq, df, miss = repeat(d)
        o, r4 = load(d, "e5"), load(d, "r4a")
        same4 = r4 is not None and o is not None and np.array_equal(o["meta"], r4["meta"]) and list(o["fam"]) == list(r4["fam"])
        L.append(f"  {NAME[d]}: {len(fs)} of {n} folds; repeat: {eq} equal, {df} differ, {miss} without round 5's file; "
                 f"round 4's cases equal to E5's: {'yes' if same4 else 'no'}")
        if o is not None:
            S[d] = o
            if same4:
                R4[d] = r4
    L.append("")
    if len(S) < len(SETS):
        L.append("E5: not all folds present; not judged")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        return

    g = np.random.default_rng(0)
    idx, W, W2, val, fb = {}, {}, {}, {}, {}
    for d in SETS:
        o, icu = S[d], dev2.FIELD[d] == "icu"
        u = "one" if icu else "all"
        s, s2 = bench.select(o), bench.select(o, n=2)
        n = len(np.unique(o["world"]))
        idx[d] = g.integers(0, n, (B, n))
        ia = bench.ALPHAS.index(ALPHA[d])
        arms = sorted({k[0] for k in o["code"]}, key=list(dev2.VARIANTS("e5", d)).index)
        for a in arms:
            W[d, a] = t.per_world(o, (a, u), s)
            fb[d, a] = bench.by_world(o["false"][a, u][ia].astype(float), o["world"])[1].mean() - ALPHA[d]
            if a in TWO or a == "V3":
                W2[d, a] = per_world2(o, (a, u), s2)
        if not icu:
            W[d, "agreement"] = t.per_world(o, ("V3", "one"), s)
            fb[d, "agreement"] = bench.by_world(o["false"]["V3", "one"][ia].astype(float), o["world"])[1].mean() - ALPHA[d]
        if d in R4:
            r4 = R4[d]
            W[d, "copy V3"], W[d, "copy"] = t.per_world(r4, ("R4A copy", u), s), t.per_world(r4, ("V2 check", u), s)
            fb[d, "copy"] = bench.by_world(r4["false"]["V2 check", u][ia].astype(float), r4["world"])[1].mean() - ALPHA[d]

    full = {d: np.arange(len(np.unique(S[d]["world"]))) for d in SETS}
    PT, BT = {}, {}                                                         # point value and the B resampled values, once per arm and set

    def vals(d, a, two):
        if (d, a, two) not in PT:
            w = (W2 if two else W)[d, a]
            PT[d, a, two] = t.value([w], full[d], ALPHA[d])
            BT[d, a, two] = np.array([t.value([w], idx[d][b], ALPHA[d]) for b in range(B)])
        return PT[d, a, two], BT[d, a, two]

    def delta(d, a, two=False):
        ref = "copy V3" if a == "copy" else "V3"
        (p0, b0), (p1, b1) = vals(d, ref, two), vals(d, a, two)
        return p0 - p1, b0 - b1

    has = {a: [d for d in SETS if (d, a) in W] for a in PARTS}
    L.append("== VOUCH-3 (\"V3\"): net right at equal measured false blame = the promise, one broken sensor (large, stuck left out) ==")
    L.append("  " + "  ".join(f"{NAME[d]} {t.value([W[d, 'V3']], full[d], ALPHA[d]):.3f}" for d in SETS))
    L.append("")
    L.append("== Delta = V3 minus V3 without the part [95%, resamples of test worlds]; mean over the sets where the part exists, each set "
             "the same weight; the line: helps above 0, no effect at 0, hurts below 0 ==")
    verdict = {}
    for two in (False, True):
        if two:
            L.append("")
            L.append("== Pairs and recheck, judged on two broken sensors (large; both and only both named), at equal measured false blame "
                     "= the promise ==")
            L.append("  V3 on two broken: " + "  ".join(f"{NAME[d]} {t.value([W2[d, 'V3']], full[d], ALPHA[d]):.3f}"
                                                        for d in SETS if (d, "V3") in W2 and (d, "no pairs") in W2))
        for a in (TWO if two else PARTS):
            ds = has[a]
            if not ds:
                continue
            dd = {d: delta(d, a, two) for d in ds}
            point = {d: x[0] for d, x in dd.items()}
            boot = np.stack([dd[d][1] for d in ds], 1)
            per = {d: np.quantile(boot[:, j], [.025, .975]) for j, d in enumerate(ds)}
            m = float(np.mean(list(point.values())))
            lo, hi = np.quantile(boot.mean(1), [.025, .975])
            v = "helps" if m > 0 else ("no effect" if m == 0 else "hurts")
            if two or a not in TWO:
                verdict[a] = (v, m)
            lab = LABEL.get(a, a[3:] if a.startswith("no ") else a)
            L.append(f"  {lab:32s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {v:9s}" + (" (one broken; judged on two below)" if (a in TWO and not two) else "")
                     + " | " + "  ".join(f"{NAME[d]} {point[d]:+.3f} [{per[d][0]:+.3f}, {per[d][1]:+.3f}]" for d in ds))
    L.append("")
    L.append("== Measured false blame at the promised limit minus the promise, per arm (shown; the limit is from left-out peaks in every arm) ==")
    for a in ["V3"] + PARTS:
        ds = [d for d in SETS if (d, a) in fb]
        if ds:
            L.append(f"  {LABEL.get(a, a):32s} " + "  ".join(f"{NAME[d]} {fb[d, a]:+.3f}" for d in ds))
    L.append("")

    U = {}
    for u in e5.SUBSETS:
        fs = [e5.KEEP / e5.name(u, k) for k in range(8)]
        if all(f.exists() for f in fs):
            o = bench.stack([pickle.loads(f.read_bytes()) for f in fs])
            U[u] = t.value([t.per_world(o, ("V3", "all"), bench.select(o))], np.arange(8), ALPHA["dsads"])
    L.append(f"== Fewer IMUs, DSADS (described only): V3's net right at equal measured false blame 0.125 per subset of the 5 IMUs, "
             f"{len(U)} of {len(e5.SUBSETS)} subsets present; each subset its own bench and cases ==")
    for n in (2, 3, 4):
        v = [x for u, x in U.items() if len(u) == n]
        if v:
            best, worst = max((x, u) for u, x in U.items() if len(u) == n), min((x, u) for u, x in U.items() if len(u) == n)
            L.append(f"  {n} IMUs: mean {np.mean(v):.3f} over {len(v)} subsets, smallest {worst[0]:.3f} (IMUs {worst[1]}), largest {best[0]:.3f} (IMUs {best[1]})")
    if ("dsads", "V3") in W:
        L.append(f"  5 IMUs: {t.value([W['dsads', 'V3']], full['dsads'], ALPHA['dsads']):.3f} (E5's V3 on DSADS)")
    L.append("  IMUs: 0 torso, 1 right arm, 2 left arm, 3 right leg, 4 left leg")
    L.append("")
    out = {k: [LABEL.get(a, a[3:] if a.startswith("no ") else a) for a, (v, _) in verdict.items() if v == k] for k in ("helps", "no effect", "hurts")}
    L.append(f"E5: {len(out['helps'])} of {len(verdict)} parts help; helps: {', '.join(out['helps']) or 'none'}; "
             f"no effect: {', '.join(out['no effect']) or 'none'}; hurts: {', '.join(out['hurts']) or 'none'}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
