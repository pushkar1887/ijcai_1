"""Round 4, step 2 (plan 5.13): the rule of plan 5.11, unchanged, applied to sweep r4a on the development data, plus the reports fixed before
the sweep that are not part of the rule. Development data only.

Delta(c, d) = net right at equal measured false blame = the promise, of config c on development set d, minus that of the best baseline of d
(as in the E1 test). Reference = VOUCH-2 ("I2+I3" of sweep s1). Both changes exist in every field, so D-bar is over all seven sets.
Before anything is judged, VOUCH-2 inside sweep r4a ("V2 check") must give exactly the outcomes of sweep s1 on every set.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\r4_select.py      -> caf/results/dev2/r4_select.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import dev2  # noqa: E402
import dev2_test as d2  # noqa: E402
import e1_test as t  # noqa: E402
import r3_select as r3  # noqa: E402

OUT = ROOT / "caf" / "results" / "dev2" / "r4_select.txt"
SETS, REF, CHECK = r3.SETS, r3.REF, "V2 check"
SINGLE, BOTH = ("R4A copy", "R4B context"), "R4A+R4B"
SIMPLE = [REF, "R4A copy", "R4B context", BOTH]                             # from the simplest choice to the most complex (rule 4: "next simpler")


def table(drop=("stuck",)):
    """As r3_select.table, with the case selection of the E1 test (drop: fault families left out)."""
    D, best = {}, {}
    for d in SETS:
        M, ref = d2.methods(d)
        if ref is None:
            continue
        al, s = d2.ALPHA[d], bench.select(ref, drop=drop)
        W = {k: [t.per_world(o, q, s) for o, q in v] for k, v in M.items()}
        n = W[next(iter(W))][0][0].shape[1]
        v = {k: t.value(W[k], np.arange(n), al) for k in W}
        b = max((k for k in v if not k.startswith("V2")), key=v.get)
        best[d] = (b, v[b])
        a = bench.ALPHAS.index(al)
        for k in v:
            if k.startswith("V2"):
                o, q = M[k][0]
                fb = bench.by_world(o["false"][q][a].astype(float), o["world"])[1].mean()
                D[k[3:], d] = (v[k] - v[b], fb - al)
    return D, best


def same_as_s1(L):
    """VOUCH-2 in r4a against VOUCH-2 in s1, fold by fold: outcomes equal, cuts equal up to the last bits (GitHub runners)."""
    ok = True
    for d in SETS:
        A = sorted(d2.DEV.glob(f"{d}_r4a_*_*.pkl"))
        if not A:
            L.append(f"  {d:9s} no r4a outcomes yet")
            ok = False
            continue
        bad = []
        for p in A:
            q = p.with_name(p.name.replace("_r4a_", "_s1_"))
            a, b = pickle.loads(p.read_bytes()), pickle.loads(q.read_bytes())
            u = "all" if (CHECK, "all") in a["code"] else "one"
            ka, kb = (CHECK, u), ("I2+I3", u)
            same = all(np.array_equal(a[x][ka], b[x][kb]) for x in ("code", "null", "delay", "false"))
            same &= np.allclose(a["cuts"][ka], b["cuts"][kb], rtol=1e-9, atol=0)
            same &= np.array_equal(a["meta"], b["meta"]) and list(a["fam"]) == list(b["fam"])
            if not same:
                bad.append(p.name)
        ok &= not bad
        L.append(f"  {d:9s} {len(A)} folds: " + ("all equal to sweep s1" if not bad else "DIFFERENT: " + ", ".join(bad)))
    return ok


def limit_ratio(d, c, ref=CHECK):
    """Mean over folds of the limit at the promise of config c over that of VOUCH-2, both from sweep r4a (report 2)."""
    a, r = bench.ALPHAS.index(d2.ALPHA[d]), []
    for p in sorted(d2.DEV.glob(f"{d}_r4a_*_*.pkl")):
        o = pickle.loads(p.read_bytes())
        u = "all" if (c, "all") in o["cuts"] else "one"
        r.append(o["cuts"][c, u][a] / o["cuts"][ref, u][a])
    return float(np.mean(r)) if r else np.nan


def choose(D, L):
    kept = {}
    L.append("Rule 1, single changes against VOUCH-2:")
    for c in SINGLE:
        ok, g = r3.judge(D, c, REF, L)
        if ok:
            kept[c] = g
    L.append("Kept single changes: " + (", ".join(kept) or "none"))
    if not kept:
        L.append("Rule 6: nothing is kept, VOUCH-2 stays (no freeze-3, no E1R-2)")
        return REF
    pick = max(kept, key=kept.get)
    cand = [REF] + list(kept)
    if len(kept) == 2:
        L.append("Rule 3, the combination of the kept changes:")
        gc = np.mean([D[BOTH, d][0] - D[REF, d][0] for d in SETS])
        L.append(f"  {BOTH} gain {gc:+.4f} against the best single change {pick} {kept[pick]:+.4f} -> "
                 + ("the combination replaces it" if gc >= kept[pick] else "the single change stays"))
        cand.append(BOTH)
        if gc >= kept[pick]:
            pick = BOTH
    L += ["", "Rule 4, leave one development set out (largest mean Delta over the other six):"]
    X = {c: np.array([D[c, d][0] for d in SETS]) for c in cand}
    wins = {c: 0 for c in X}
    for i, d in enumerate(SETS):
        m = {c: np.delete(x, i).mean() for c, x in X.items()}
        w = max(m, key=m.get)
        wins[w] += 1
        L.append(f"  without {d:9s}: " + "  ".join(f"{c} {m[c]:+.4f}" for c in X) + f"   -> {w}")
    L.append("  wins: " + ", ".join(f"{c} {n}" for c, n in wins.items()))
    order = [c for c in SIMPLE if c in X]
    for c in order[order.index(pick)::-1]:                                  # the choice, else the next simpler one that passes
        if c == REF or wins[c] >= 6:
            L.append(f"Final choice: {c}" + ("" if c == pick else f" (rules 1-3 chose {pick}, which wins only {wins[pick]} of 7 pools)"))
            return c
    return REF


def main():
    L = [__doc__.splitlines()[0], ""]
    L.append("Check: VOUCH-2 inside r4a against sweep s1")
    if not same_as_s1(L):
        L.append("STOP: the reference is not reproduced; nothing is judged")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        raise SystemExit(1)
    D, best = table()
    configs = [REF, CHECK] + list(SINGLE) + [BOTH]
    L += ["", "Delta per set (config minus best baseline at equal false blame = the promise), stuck left out (the E1 selection):"]
    L.append("  " + f"{'config':18s}" + "".join(f"{d:>10s}" for d in SETS) + f"{'mean':>10s}")
    for c in configs:
        x = [D[c, d][0] for d in SETS if (c, d) in D]
        L.append("  " + f"{c:18s}" + "".join(f"{D[c, d][0]:+10.3f}" if (c, d) in D else f"{'':>10s}" for d in SETS)
                 + (f"{np.mean(x):+10.4f}" if len(x) == len(SETS) else ""))
    L.append("  best baseline   " + "".join(f"{best[d][0].split()[0] + ' ' + format(best[d][1], '.3f'):>10s}" for d in SETS))
    L.append("  false blame at the promised limit minus the promise:")
    for c in configs:
        L.append("  " + f"{c:18s}" + "".join(f"{D[c, d][1]:+10.3f}" if (c, d) in D else f"{'':>10s}" for d in SETS))
    L.append("")
    final = choose(D, L)
    L += ["", "Reported, not part of the rule (plan 5.13):", "1. Without replay faults (stuck and replay left out):"]
    Dn, _ = table(("stuck", "replay"))
    for c in configs:
        x = [Dn[c, d][0] for d in SETS if (c, d) in Dn]
        L.append("  " + f"{c:18s}" + "".join(f"{Dn[c, d][0]:+10.3f}" if (c, d) in Dn else f"{'':>10s}" for d in SETS)
                 + (f"{np.mean(x):+10.4f}" if len(x) == len(SETS) else ""))
    for c in SINGLE + (BOTH,):
        g = np.mean([D[c, d][0] - D[REF, d][0] for d in SETS])
        gn = np.mean([Dn[c, d][0] - Dn[REF, d][0] for d in SETS])
        L.append(f"  {c}: D-bar change {g:+.4f} with replay, {gn:+.4f} without")
    L.append("2. Limit at the promise over VOUCH-2's (mean over folds, both from r4a):")
    for c in SINGLE + (BOTH,):
        L.append(f"  {c:18s}" + "".join(f"{limit_ratio(d, c):10.3f}" for d in SETS))
    L.append(f"Final choice: {final}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
