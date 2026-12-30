"""E4 (plan 10, written down on 2026-12-30 before any code or run): when does VOUCH's promise hold? Reads data/proc/e4/ (development data).

--locked: E4L (written down on 2026-12-30 before the run), the same tables of (a) and (c) and the same line on the locked round-2 sets; the
repeat is against E1R-3's "V3 check". Nothing else is computed on them.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e4_test.py [--locked]   ->  caf/results/e4/e4.txt (e4l.txt)
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e4  # noqa: E402

OUT = ROOT / "caf" / "results" / "e4" / "e4.txt"
NAME = {"dsads": "DSADS", "realdisp": "REALDISP", "plant": "multi-mode TEP", "pamap2": "PAMAP2", "tep": "TEP", "cinc": "CinC", "vtac": "VTaC",
        "luo": "Luo 2020", "hydraulic": "hydraulic rig", "vitaldb": "VitalDB"}
B = 10000
LOCK = "--locked" in sys.argv
if LOCK:
    OUT = OUT.with_name("e4l.txt")
SETS, TITLE, OLD = (e4.LOCKED, "E4L", "E1R-3") if LOCK else (e4.SETS, "E4", "round 5")


def files(data, what="k"):
    J = e4.jobs(data, what)
    fs = [e4.KEEP / f"{d}_{w}_{p}_{k}.pkl" for d, w, p, k in J]
    return [pickle.loads(f.read_bytes()) for f in fs if f.exists()], len(J)


def ci(v):
    return bench.ci(v, B)


def per_world(F, K, u, ia, name="same"):
    """{(part, fold, world): mean false blame over its healthy runs, then over the draws} for K, use u, alpha index ia."""
    acc = {}
    for f in F:
        for r in f["rows"]:
            if r["K"] != K or name not in r["res"]:
                continue
            x = r["res"][name]
            fb = x["false"][u][ia].astype(float)
            for w in np.unique(x["world"]):
                acc.setdefault((f["part"], f["fold"], int(w)), []).append(fb[x["world"] == w].mean())
    return {k: float(np.mean(v)) for k, v in acc.items()}


def finite(F, K, u, ia):
    c = [np.isfinite(r["cut"][u][ia]) for f in F for r in f["rows"] if r["K"] == K]
    return float(np.mean(c)) if c else np.nan


def fmt(v):
    m, lo, hi = ci(list(v.values()))
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]", lo


def main():
    L = ["E4L (plan 10, written down on 2026-12-30 before the run): E4's (a) and (c) on the locked round-2 sets" if LOCK else __doc__.splitlines()[0], ""]
    S, ok_all, verdict = {}, True, []
    L.append(f"Files and the repeat of {OLD} (K = all against {OLD}'s \"V3 check\", false-blame outcomes at the four alphas):")
    for d in SETS:
        F, n = files(d)
        rep = [r["rep"] if r["rep"] is not None else e4.repeat(d, f["part"], f["fold"], r["res"])        # GitHub has no round-5 files: here
               for f in F for r in f["rows"] if r["K"] == "all"]
        miss = sum(x is None for x in rep)
        same = sum(x == 0 for x in rep)
        L.append(f"  {NAME[d]}: {len(F)} of {n} folds; repeat: {same} equal, {len(rep) - same - miss} differ "
                 f"({sum(x for x in rep if x and x > 0)} outcomes), {miss} without {OLD}'s file")
        if len(F) == n:
            S[d] = F
        else:
            ok_all = False
    Fa, na = files("dsads", "act") if not LOCK else ([], -1)
    if not LOCK:
        L.append(f"  DSADS new activity: {len(Fa)} of {na} folds")
    L.append("")

    L.append("== (a) and (c): measured false blame of the healthy runs of the test worlds, mean over worlds [95%, resamples of worlds];"
             " the test at each set's promise, rule \"all\" (ICU: its one split fit) ==")
    for d, F in S.items():
        al, icu = e4.ALPHA[d], e4.field_of(d) == "icu"
        u = "one" if icu else "all"
        ia = bench.ALPHAS.index(al)
        Ks = sorted({r["K"] for f in F for r in f["rows"]}, key=lambda x: (x == "all", x if x != "all" else 0))
        L.append(f"  {NAME[d]} (promise {al}):")
        for K in Ks:
            nl = sorted({r["nlimit"] for f in F for r in f["rows"] if r["K"] == K})
            fin = finite(F, K, u, ia)
            v = per_world(F, K, u, ia)
            lab = f"K = {K}" + (f" ({nl[0]} to {nl[-1]})" if K == "all" and len(nl) > 1 else (f" ({nl[0]})" if K == "all" else ""))
            row = f"    {lab:22s} {len(v):4d} test worlds  finite limit {fin:.2f}  "
            if fin < 1:
                row += "limit infinite (nobody blamed): not tested"
                if fin > 0:
                    row += f" [FLAG] finite in a share {fin:.2f}"
            else:
                s, lo = fmt(v)
                good = lo <= al + 1e-12
                verdict.append((d, K, good))
                row += f"\"{u}\" {s} -> {'ok' if good else 'ABOVE THE PROMISE'}"
                if not icu:
                    s1, _ = fmt(per_world(F, K, "one", ia))
                    row += f" | \"one\" {s1}"
            row += "   all alphas " + " ".join(f"{a}: {np.mean(list(per_world(F, K, u, i).values())):.3f}" if finite(F, K, u, i) == 1 else f"{a}: inf"
                                           for i, a in enumerate(bench.ALPHAS))
            L.append(row)
    L.append("")
    if ok_all:
        npass = sum(g for _, _, g in verdict)
        L.append(f"{TITLE}: {npass} of {len(verdict)} tested (set, K) within the promise -> {'PASS' if npass == len(verdict) else 'NO PASS'}")
    else:
        L.append(f"{TITLE}: not all folds present; not judged")
    L.append("")

    if "plant" in S:
        F = S["plant"]
        ia = bench.ALPHAS.index(e4.ALPHA["plant"])
        L.append("== (b) new mode, multi-mode TEP (described only): false blame at the promise 0.1, rule \"all\"; rows: the mode fitted, "
                 "columns: the mode of the healthy test runs (the diagonal is (a)'s K = all) ==")
        modes = (2, 3, 4, 5, 6)
        L.append("    fitted \\ run    " + "".join(f"{m:>16d}" for m in modes))
        off = []
        for a in modes:
            Fa_ = [f for f in F if f["part"] == a]
            cells = []
            for b in modes:
                nm = "same" if a == b else f"mode {b}"
                v = per_world(Fa_, "all", "all", ia, nm)
                if a != b:
                    off += [(a, b, *k, x) for k, x in v.items()]
                cells.append(f"{np.mean(list(v.values())):.3f} ({len(v):2d})" if v else "-")
            L.append(f"    mode {a}          " + "".join(f"{c:>16s}" for c in cells))
        if off:
            m, lo, hi = ci([x[-1] for x in off])
            L.append(f"    other modes, all pairs: {m:.3f} [{lo:.3f}, {hi:.3f}] over {len(off)} (fitted mode, test fault) pairs")
        L.append("")

    if len(Fa) == na:
        ia = bench.ALPHAS.index(e4.ALPHA["dsads"])
        L.append("== (b) new activity, DSADS (described only): fitted on activities 1 to 12 of the 7 training people; the left-out person's "
                 "healthy runs, false blame at the promise 0.125 [95%, resamples of the 8 people] ==")
        for nm, lab in (("same", "activities 1 to 12 (new person)"), ("new", "activities 13 to 19 (new person, new activities)")):
            for u in ("all", "one"):
                v = per_world(Fa, "all", u, ia, nm)
                s, _ = fmt(v)
                L.append(f"    {lab:50s} \"{u}\" {s}   all alphas " + " ".join(
                    f"{a}: {np.mean(list(per_world(Fa, 'all', u, i, nm).values())):.3f}" for i, a in enumerate(bench.ALPHAS)))
        L.append("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
