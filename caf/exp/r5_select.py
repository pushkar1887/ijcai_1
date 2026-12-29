"""Round 5, VOUCH line (plan 5.14, written down on 2026-12-29 before any code or sweep): rules 1 and 3 to 7 of plan 5.11 unchanged, with
VOUCH-3 as the reference in place of VOUCH-2, applied to sweep r5 on the development data; plus rule 8: the chosen recipe's D-bar without
replay faults is not below VOUCH-2's (r4a's "V2 check", the same folds). Development data only.

Delta(c, d) = net right at equal measured false blame = the promise, of config c on development set d, minus that of the best baseline of d
(as in the E1 test). Reference = VOUCH-3 ("V3 check" inside r5, which must repeat r4a's "R4A copy" on every fold; on wearables up to the
CPU effect of plan 5.13, which is counted and shown). R5J exists only in the ICU and is judged on CinC and VTaC (rule 5); the combination
R5J+R5C is R5C outside the ICU.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\r5_select.py      -> caf/results/dev2/r5_select.txt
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

d2.SETS = tuple(d2.SETS) + ("r5",) if "r5" not in d2.SETS else d2.SETS
OUT = ROOT / "caf" / "results" / "dev2" / "r5_select.txt"
SETS, REF, V2 = r3.SETS, "V3 check", "V2 check"
J, C, BOTH = "R5J joint windows", "R5C copy branch", "R5J+R5C"
SIMPLE = [REF, J, C, BOTH]                                                  # from the simplest choice to the most complex (rule 4)
ICU = ("cinc", "vtac")


def table(drop=("stuck",)):
    """{(config, set): (Delta, false blame at the promised limit minus the promise)} and the best baseline per set (as r4_select.table)."""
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


def per_kind():
    """Net right at equal false blame = the promise per fault kind and set, for VOUCH-2, VOUCH-3, R5C and (ICU) R5J+R5C. Reported only."""
    show = [V2, REF, C, BOTH]
    L = []
    for d in SETS:
        M, ref = d2.methods(d)
        if ref is None:
            continue
        al = d2.ALPHA[d]
        ks = [f"V2 {c}" for c in show if f"V2 {c}" in M]                   # in the order of show; BOTH only in the ICU
        L.append(f"  {d}: " + " / ".join(k[3:] for k in ks))
        for f in sorted(set(ref["fam"]) - {"stuck"}):
            s = bench.select(ref, drop=("stuck",), only=(f,))
            if not s.any():
                continue
            v = []
            for k in ks:
                W = [t.per_world(o, q, s) for o, q in M[k]]
                v.append(t.value(W, np.arange(W[0][0].shape[1]), al))
            L.append(f"    {f:12s} " + "  ".join(f"{x:.3f}" for x in v)
                     + f"   V3-V2 {v[1] - v[0]:+.3f}  R5C-V3 {v[2] - v[1]:+.3f}" + (f"  both-V3 {v[3] - v[1]:+.3f}" if len(v) > 3 else ""))
    return L


def same_as_r4a(L):
    """VOUCH-3 in r5 against VOUCH-3 in r4a, fold by fold. Plant and ICU must be equal; wearables may differ by the CPU's kernel (plan 5.13)."""
    ok = True
    for d in SETS:
        A = sorted(d2.DEV.glob(f"{d}_r5_*_*.pkl"))
        if not A:
            L.append(f"  {d:9s} no r5 outcomes yet")
            ok = False
            continue
        n4 = len(list(d2.DEV.glob(f"{d}_r4a_*_*.pkl")))
        if len(A) != n4:
            L.append(f"  {d:9s} {len(A)} of {n4} folds: not complete")
            ok = False
            continue
        bad = []
        for p in A:
            a, b = pickle.loads(p.read_bytes()), pickle.loads(p.with_name(p.name.replace("_r5_", "_r4a_")).read_bytes())
            u = "all" if (REF, "all") in a["code"] else "one"
            same = all(np.array_equal(a[x][REF, u], b[x]["R4A copy", u]) for x in ("code", "null", "delay", "false"))
            same &= np.array_equal(a["meta"], b["meta"]) and list(a["fam"]) == list(b["fam"])
            if not same:
                bad.append(p.name)
        wear = dev2.FIELD[d] == "wearables"
        if bad and not wear:
            ok = False
        L.append(f"  {d:9s} {len(A)} folds: " + ("all equal to r4a" if not bad else
                 (f"{len(bad)} differ (wearables: the CPU kernel of plan 5.13, counted, not a stop)" if wear else "DIFFERENT: " + ", ".join(bad))))
    return ok


def comb(D, d):
    return D[BOTH, d] if (BOTH, d) in D else D[C, d]


def choose(D, L):
    kept = {}
    L.append("Rule 1, single changes against VOUCH-3:")
    for c in (J, C):
        ok, g = r3.judge(D, c, REF, L)
        if ok:
            kept[c] = g
    L.append("Kept single changes: " + (", ".join(kept) or "none"))
    if not kept:
        L.append("Rule 6: nothing is kept, VOUCH-3 stays")
        return REF
    pick = max(kept, key=kept.get)
    cand = [REF] + list(kept)
    if len(kept) == 2:
        gc = np.mean([comb(D, d)[0] - D[REF, d][0] for d in SETS])
        L.append(f"Rule 3: {BOTH} (R5C outside the ICU) gain {gc:+.4f} against the best single change {pick} {kept[pick]:+.4f} -> "
                 + ("the combination replaces it" if gc >= kept[pick] else "the single change stays"))
        cand.append(BOTH)
        if gc >= kept[pick]:
            pick = BOTH
    L += ["", "Rule 4, leave one development set out (largest mean Delta over the other six; where a change does not apply, VOUCH-3's):"]
    X = {c: np.array([(comb(D, d) if c == BOTH else D.get((c, d), D[REF, d]))[0] for d in SETS]) for c in cand}
    wins = {c: 0 for c in X}
    for i, d in enumerate(SETS):
        m = {c: np.delete(x, i).mean() for c, x in X.items()}
        w = max(m, key=m.get)
        wins[w] += 1
        L.append(f"  without {d:9s}: " + "  ".join(f"{c} {m[c]:+.4f}" for c in X) + f"   -> {w}")
    L.append("  wins: " + ", ".join(f"{c} {n}" for c, n in wins.items()))
    Dn, _ = table(("stuck", "replay"))
    v2n = np.mean([Dn[V2, d][0] for d in SETS])
    order = [c for c in SIMPLE if c in X]
    for c in order[order.index(pick)::-1]:                                  # the choice, else the next simpler one that passes rules 4 and 8
        if c == REF:
            L.append("Final choice: VOUCH-3 (V3 check)" + ("" if c == pick else f" (rules 1-3 chose {pick})"))
            return c
        cn = np.mean([(comb(Dn, d) if c == BOTH else Dn.get((c, d), Dn[REF, d]))[0] for d in SETS])
        r8 = cn >= v2n
        L.append(f"Rule 8, {c}: D-bar without replay {cn:+.4f} against VOUCH-2's {v2n:+.4f} -> {'yes' if r8 else 'NO'}; rule 4 wins {wins[c]} of 7")
        if wins[c] >= 6 and r8:
            L.append(f"Final choice: {c}" + ("" if c == pick else f" (rules 1-3 chose {pick})"))
            return c
    return REF


def main():
    L = [__doc__.splitlines()[0], "", "Check: VOUCH-3 inside r5 against r4a's R4A copy"]
    if not same_as_r4a(L):
        L.append("STOP: the reference is not reproduced (or not complete); nothing is judged")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
        print("\n".join(L))
        raise SystemExit(1)
    D, best = table()
    configs = [V2, REF, J, C, BOTH]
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
    L += ["", "Reported, not part of the rule (plan 5.14): without replay faults (stuck and replay left out):"]
    Dn, _ = table(("stuck", "replay"))
    for c in configs:
        x = [Dn[c, d][0] for d in SETS if (c, d) in Dn]
        L.append("  " + f"{c:18s}" + "".join(f"{Dn[c, d][0]:+10.3f}" if (c, d) in Dn else f"{'':>10s}" for d in SETS)
                 + (f"{np.mean(x):+10.4f}" if len(x) == len(SETS) else ""))
    L.append("Limit at the promise over VOUCH-3's (mean over folds, both from r5):")
    for c in (J, C, BOTH):
        r = []
        for d in SETS:
            a, v = bench.ALPHAS.index(d2.ALPHA[d]), []
            for p in sorted(d2.DEV.glob(f"{d}_r5_*_*.pkl")):
                o = pickle.loads(p.read_bytes())
                u = "all" if (REF, "all") in o["cuts"] else "one"
                if (c, u) in o["cuts"]:
                    v.append(o["cuts"][c, u][a] / o["cuts"][REF, u][a])
            r.append(f"{np.mean(v):10.3f}" if v else f"{'':>10s}")
        L.append(f"  {c:18s}" + "".join(r))
    L += ["", "Per fault kind (reported, plan 5.14): net right at equal false blame = the promise, VOUCH-2 / VOUCH-3 / R5C (ICU: and R5J+R5C);",
          "  the false blame curve is the whole set's, only the faults counted change:"]
    L += per_kind()
    L.append(f"Final choice: {final}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
