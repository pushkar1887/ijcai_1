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


# ---- E5X and E5L (plan 10, written down on 2026-12-31 before any code or run); main() above is E5's scorer, unchanged
CROSS = dev2.CROSS
LOCKED = ("luo", "hydraulic", "vitaldb")
LNAME = {"luo": "Luo", "hydraulic": "rig", "vitaldb": "VitalDB"}


def lab(a):
    return LABEL.get(a, a[3:] if a.startswith("no ") else a)


def judge(W, W2, idx, alpha, sets, parts, two_parts):
    """As main(): Delta = V3 minus the arm on every set where the arm exists, paired 95% intervals, the mean over those sets and its
    interval (every set's worlds resampled at once); the arms of two_parts also on two broken sensors (W2).
    -> [(arm, two, mean, lo, hi, verdict, {set: (point, lo, hi)})]"""
    PT, BT, out = {}, {}, []

    def vals(d, a, two):
        if (d, a, two) not in PT:
            w = (W2 if two else W)[d, a]
            PT[d, a, two] = t.value([w], np.arange(idx[d].shape[1]), alpha[d])
            BT[d, a, two] = np.array([t.value([w], idx[d][b], alpha[d]) for b in range(B)])
        return PT[d, a, two], BT[d, a, two]

    for two in (False, True):
        for a in (two_parts if two else parts):
            ds = [d for d in sets if (d, a) in (W2 if two else W)]
            if not ds:
                continue
            pt, bt = {}, {}
            for d in ds:
                (p0, b0), (p1, b1) = vals(d, "V3", two), vals(d, a, two)
                pt[d], bt[d] = p0 - p1, b0 - b1
            m = float(np.mean([pt[d] for d in ds]))
            lo, hi = np.quantile(np.stack([bt[d] for d in ds], 1).mean(1), [.025, .975])
            per = {d: (pt[d], *np.quantile(bt[d], [.025, .975])) for d in ds}
            out.append((a, two, m, lo, hi, "helps" if m > 0 else ("no effect" if m == 0 else "hurts"), per))
    return out


def rows_text(rows, names, two):
    return [f"  {lab(a):32s} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {v:9s}" + (" (one broken; judged on two below)" if (a in TWO and not two) else "")
            + " | " + "  ".join(f"{names[d]} {p:+.3f} [{q:+.3f}, {r:+.3f}]" for d, (p, q, r) in per.items())
            for a, tw, m, lo, hi, v, per in rows if tw == two]


def fb_of(o, q, alpha):
    return bench.by_world(o["false"][q][bench.ALPHAS.index(alpha)].astype(float), o["world"])[1].mean() - alpha


def write(L, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def cross():
    """E5X: VOUCH-3 without its relations between sensors (between, ICU timing, and joint together) against E5's V3 on E5's cases, the
    seven development sets; on the plant the arm is E5's "no between relations". Resamples drawn as in main(), so the plant's are E5's."""
    out = OUT.with_name("e5x.txt")
    L = ["E5X (plan 10, written down on 2026-12-31 before any code or run): VOUCH-3 without its relations between sensors (between, ICU "
         "timing, and joint together) on the seven development sets, against E5's V3 on E5's cases", ""]
    S, X = {}, {}
    L.append("Files; the arm's cases against E5's (worlds, cases, fault kinds):")
    for d in SETS:
        o, (fe, ne) = load(d, "e5"), files(d, "e5")
        if dev2.FIELD[d] == "plant":
            L.append(f"  {NAME[d]}: no joint relation; the arm is E5's \"no between relations\" ({len(fe)} of {ne} folds of E5)")
            if o is not None:
                S[d] = o
            continue
        (fs, n), x = files(d, "e5x"), load(d, "e5x")
        if o is not None and x is not None:
            if not (np.array_equal(o["world"], x["world"]) and np.array_equal(o["meta"], x["meta"]) and list(o["fam"]) == list(x["fam"])):
                raise SystemExit(f"{NAME[d]}: the arm made other cases than E5's run; stop")
            S[d], X[d] = o, x
        L.append(f"  {NAME[d]}: {len(fs)} of {n} folds; cases equal to E5's: {'yes' if d in X else 'not compared'}")
    L.append("")
    if len(S) < len(SETS) or len(X) < len(SETS) - 2:
        return write(L + ["E5X: not all folds present; not judged"], out)

    g = np.random.default_rng(0)
    idx, W, W2, fb, single = {}, {}, {}, {}, {}
    for d in SETS:
        o, u = S[d], "one" if dev2.FIELD[d] == "icu" else "all"
        s, s2 = bench.select(o), bench.select(o, n=2)
        n = len(np.unique(o["world"]))
        idx[d] = g.integers(0, n, (B, n))
        W[d, "V3"] = t.per_world(o, ("V3", u), s)
        if d in X:
            W[d, CROSS], fb[d] = t.per_world(X[d], (CROSS, u), s), fb_of(X[d], (CROSS, u), ALPHA[d])
            W2[d, "V3"], W2[d, CROSS] = per_world2(o, ("V3", u), s2), per_world2(X[d], (CROSS, u), s2)
            v0 = t.value([W[d, "V3"]], np.arange(n), ALPHA[d])
            single[d] = [v0 - t.value([t.per_world(o, (a, u), s)], np.arange(n), ALPHA[d]) for a in ("no between relations", "no joint relation")]
        else:
            W[d, CROSS], fb[d] = t.per_world(o, ("no between relations", u), s), fb_of(o, ("no between relations", u), ALPHA[d])
    rows = judge(W, W2, idx, ALPHA, SETS, [CROSS], (CROSS,))
    L.append("== Delta = V3 minus V3 without its relations between sensors [95%, resamples of test worlds]; one broken sensor (large, stuck "
             "left out) at equal measured false blame = the promise; mean over the seven sets, each set the same weight ==")
    L += rows_text(rows, NAME, False)
    L.append("")
    L.append("== The same on two broken sensors (both and only both named), the five sets with a joint relation (shown) ==")
    L += rows_text(rows, NAME, True)
    L.append("")
    L.append("== Beside it (shown): E5's two single Deltas per set, between relations + joint relation (points) ==")
    p = rows[0][6]
    L.append("  " + "  ".join(f"{NAME[d]} {a:+.3f} + {b:+.3f} = {a + b:+.3f} (both: {p[d][0]:+.3f})" for d, (a, b) in single.items()))
    L.append("")
    L.append("== Measured false blame at the promised limit minus the promise, the arm (shown) ==")
    L.append(f"  {lab(CROSS):32s} " + "  ".join(f"{NAME[d]} {fb[d]:+.3f}" for d in SETS))
    L.append("")
    a, tw, m, lo, hi, v, per = rows[0]
    L.append(f"E5X: relations between sensors {v} (mean Delta over the seven sets {m:+.3f} [{lo:+.3f}, {hi:+.3f}]); "
             f"above the sum of E5's two single Deltas on {sum(per[d][0] > sum(single[d]) for d in single)} of {len(single)} sets")
    write(L, out)


def locked():
    """E5L: E5 with E5X's arm on the locked round-2 sets; the repeat of E1R-3 (V3) and of E1R (the copy check's arm = VOUCH-2), the line
    and each part's verdict against E5's (E5X's for the relations between sensors)."""
    import re
    import e1r
    import e1r3
    import e5l
    out = OUT.with_name("e5l.txt")
    proc = ROOT / "data" / "proc"
    L = ["E5L (plan 10, written down on 2026-12-31 before the run): E5 with E5X's arm on the locked round-2 sets (Luo 2020, the hydraulic "
         "rig, VitalDB), seventh use", ""]
    L.append("Files; the repeat of E1R-3 (V3 against its \"V3 check\") and of E1R (the copy check's arm against E1R's VOUCH-2), every "
             "fold; the cases equal both files' or the scorer stops:")
    S = {}
    for d in LOCKED:
        u = "one" if e5l.FIELD[d] == "icu" else "all"
        fs = [proc / "e5l" / f"{d}_e5l_0_{k}.pkl" for k in range(e1r.FOLDS[d])]
        R, e3, e1 = [], 0, 0
        for f in (f for f in fs if f.exists()):
            a = pickle.loads(f.read_bytes())
            b, c = (pickle.loads((proc / w / f.name.replace("_e5l_", "_vouch_")).read_bytes()) for w in ("e1r3", "e1r"))
            if not (e1r3.same_cases(a, b) and e1r3.same_cases(a, c)):
                raise SystemExit(f"{f.name}: the cases differ from E1R-3's or E1R's; stop")
            e3 += all(np.array_equal(a[x]["V3", u], b[x]["V3 check", u]) for x in ("code", "null", "delay", "false"))
            e1 += all(np.array_equal(a[x][e5l.COPY, u], c[x]["VOUCH", u]) for x in ("code", "null", "delay", "false"))
            R.append(a)
        L.append(f"  {LNAME[d]}: {len(R)} of {len(fs)} folds; repeat of E1R-3: {e3} equal, {len(R) - e3} differ; the copy check's arm "
                 f"against E1R's VOUCH-2: {e1} equal, {len(R) - e1} differ")
        if len(R) == len(fs):
            S[d] = bench.stack(R)
    L.append("")
    if len(S) < len(LOCKED):
        return write(L + ["E5L: not all folds present; not judged"], out)

    AL = {d: 0.10 for d in LOCKED}
    PL = [e5l.COPY if a == "copy" else a for a in PARTS if a != "no boundary rule"] + [CROSS]
    g = np.random.default_rng(0)
    idx, W, W2, fb = {}, {}, {}, {}
    for d in LOCKED:
        o, icu = S[d], e5l.FIELD[d] == "icu"
        u = "one" if icu else "all"
        s, s2 = bench.select(o), bench.select(o, n=2)
        n = len(np.unique(o["world"]))
        idx[d] = g.integers(0, n, (B, n))
        for a in e5l.arms(d):
            W[d, a], fb[d, a] = t.per_world(o, (a, u), s), fb_of(o, (a, u), AL[d])
            if a in TWO or a == "V3":
                W2[d, a] = per_world2(o, (a, u), s2)
        if not icu:
            W[d, "agreement"], fb[d, "agreement"] = t.per_world(o, ("V3", "one"), s), fb_of(o, ("V3", "one"), AL[d])
        if CROSS not in e5l.arms(d):                                        # the rig: E5X's arm is "no between relations"
            W[d, CROSS], fb[d, CROSS] = W[d, "no between relations"], fb[d, "no between relations"]
    rows = judge(W, W2, idx, AL, LOCKED, PL, TWO)
    L.append("== VOUCH-3 (\"V3\"): net right at equal measured false blame = the promise 0.10, one broken sensor (large, stuck left out); "
             "two broken (both and only both named) ==")
    L.append("  one broken: " + "  ".join(f"{LNAME[d]} {t.value([W[d, 'V3']], np.arange(idx[d].shape[1]), AL[d]):.3f}" for d in LOCKED))
    L.append("  two broken: " + "  ".join(f"{LNAME[d]} {t.value([W2[d, 'V3']], np.arange(idx[d].shape[1]), AL[d]):.3f}"
                                         for d in LOCKED if (d, "no pairs") in W2))
    L.append("")
    L.append("== Delta = V3 minus V3 without the part [95%, resamples of test worlds]; mean over the locked sets where the part exists, each "
             "set the same weight; the line: helps above 0, no effect at 0, hurts below 0 ==")
    L += rows_text(rows, LNAME, False)
    L.append("")
    L.append("== Pairs and recheck, judged on two broken sensors (large; both and only both named), at equal measured false blame = 0.10 ==")
    L += rows_text(rows, LNAME, True)
    L.append("")
    L.append("== Measured false blame at the promised limit minus the promise, per arm (shown; the limit is from left-out peaks in every arm) ==")
    for a in ["V3"] + PL:
        ds = [d for d in LOCKED if (d, a) in fb]
        L.append(f"  {lab(a):32s} " + "  ".join(f"{LNAME[d]} {fb[d, a]:+.3f}" for d in ds))
    L.append("")
    verdict = {lab(a): v for a, two, m, lo, hi, v, per in rows if two or a not in TWO}
    ref = {}
    m5 = re.search(r"^E5: \d+ of \d+ parts help; helps: (.*?); no effect: (.*?); hurts: (.*)$", OUT.read_text(encoding="utf-8"), re.M)
    for v, grp in zip(("helps", "no effect", "hurts"), m5.groups()):
        ref |= {x: v for x in grp.split(", ") if x != "none"}
    mx = re.search(r"^E5X: relations between sensors (helps|no effect|hurts)", OUT.with_name("e5x.txt").read_text(encoding="utf-8"), re.M)
    ref[lab(CROSS)] = mx[1]
    other = [f"{x} ({v} here, {ref[x]} in E5)" for x, v in verdict.items() if ref.get(x) != v]
    L.append(f"  verdicts not the same as E5's (E5X's): {', '.join(other) or 'none'}")
    L.append("")
    grp = {k: [x for x, v in verdict.items() if v == k] for k in ("helps", "no effect", "hurts")}
    L.append(f"E5L: {len(grp['helps'])} of {len(verdict)} parts help; helps: {', '.join(grp['helps']) or 'none'}; no effect: "
             f"{', '.join(grp['no effect']) or 'none'}; hurts: {', '.join(grp['hurts']) or 'none'}; the same verdict as E5 (E5X) for "
             f"{len(verdict) - len(other)} of {len(verdict)}")
    write(L, out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    cross() if "--cross" in sys.argv else (locked() if "--locked" in sys.argv else main())
