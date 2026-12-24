"""Round 3 (plan 5.11): applies the selection rule written down before the sweeps to the development results. Development data only.

Delta(c, d) = net right at equal measured false blame = the promise, of candidate c on development set d, minus that of the best baseline of d
(as in the E1 test). Reference = VOUCH-2 ("I2+I3" of sweep s1). A candidate is judged on the sets where it exists.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\r3_select.py      -> caf/results/dev2/r3_select.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import dev2  # noqa: E402
import dev2_test as d2  # noqa: E402
import e1_test as t  # noqa: E402

OUT = ROOT / "caf" / "results" / "dev2" / "r3_select.txt"
SETS = ("pamap2", "dsads", "realdisp", "tep", "plant", "cinc", "vtac")
REF = "I2+I3"
SINGLE = ("M1 kind", "M1 hmp", "M2 reliab", "M3 quality", "M4 cusum")
GAIN, LOSS = 0.010, -0.020


def table():
    """{(config, set): (Delta, false blame at the promised limit minus the promise)} and the best baseline per set."""
    D, best = {}, {}
    for d in SETS:
        M, ref = d2.methods(d)
        if ref is None:
            continue
        al, s = d2.ALPHA[d], bench.select(ref)
        W = {k: [t.per_world(o, q, s) for o, q in v] for k, v in M.items()}
        n = W[next(iter(W))][0][0].shape[1]
        v = {k: t.value(W[k], np.arange(n), al) for k in W}
        b = max((k for k in v if not k.startswith("V2")), key=v.get)
        best[d] = (b, v[b])
        a = bench.ALPHAS.index(0.125) if al == 0.125 else bench.ALPHAS.index(0.10)
        for k in v:
            if k.startswith("V2"):
                o, q = M[k][0]
                fb = bench.by_world(o["false"][q][a].astype(float), o["world"])[1].mean()
                D[k[3:], d] = (v[k] - v[b], fb - al)
    return D, best


def judge(D, c, ref, L):
    S = [d for d in SETS if (c, d) in D and (ref, d) in D]
    if not S:
        L.append(f"  {c:16s} no results yet")
        return False, None
    g = np.mean([D[c, d][0] - D[ref, d][0] for d in S])
    by_field = {}
    for d in S:
        by_field.setdefault(dev2.FIELD[d], []).append(D[c, d][0] - D[ref, d][0])
    worst = min(np.mean(x) for x in by_field.values())
    fb = np.mean([D[c, d][1] for d in S])
    ok = g >= GAIN and worst >= LOSS and fb <= 0
    L.append(f"  {c:16s} vs {ref:10s} on {len(S)} sets: gain {g:+.4f} (needs >= {GAIN:+.3f}), worst field {worst:+.4f} (>= {LOSS:+.3f}), "
             f"false blame minus promise {fb:+.4f} (<= 0) -> {'KEEP' if ok else 'no'}   [" + ", ".join(f"{d} {D[c, d][0] - D[ref, d][0]:+.3f}" for d in S) + "]")
    return ok, g


def full(D, c):
    """Delta on every set; where c does not exist, VOUCH-2's (the change does not apply there)."""
    return np.array([D.get((c, d), D[REF, d])[0] for d in SETS])


def main():
    D, best = table()
    L = [__doc__.splitlines()[0], "", "Delta per set (config minus best baseline at equal false blame = the promise):"]
    configs = sorted({c for c, _ in D}, key=lambda c: (c != REF, c))
    L.append("  " + f"{'config':18s}" + "".join(f"{d:>10s}" for d in SETS))
    for c in configs:
        L.append("  " + f"{c:18s}" + "".join(f"{D[c, d][0]:+10.3f}" if (c, d) in D else f"{'':>10s}" for d in SETS))
    L.append("  best baseline   " + "".join(f"{best[d][0].split()[0] + ' ' + format(best[d][1], '.3f'):>10s}" for d in SETS if d in best))
    L += ["", "Rule 1 and 2, single changes against VOUCH-2:"]
    kept = {}
    for c in SINGLE:
        ok, g = judge(D, c, REF, L)
        if ok:
            kept[c] = g
    m1 = [c for c in kept if c.startswith("M1")]
    if len(m1) > 1:
        drop = min(m1, key=kept.get)
        L.append(f"  both M1 forms pass: {drop} is dropped (smaller gain)")
        kept.pop(drop)
    L += ["", "Rule 2, M5 (I5 + reliab) against M2 reliab and against VOUCH-2:"]
    a, _ = judge(D, "M5 I5+reliab", "M2 reliab", L)
    b, g5 = judge(D, "M5 I5+reliab", REF, L)
    if a and b:
        kept["M5 I5+reliab"] = g5
    L += ["", "Kept single changes: " + (", ".join(kept) or "none")]
    cand = [REF] + list(kept)
    if "r3c" in {c for c, _ in D} or any(c.startswith("C ") for c, _ in D):
        cand += sorted({c for c, _ in D if c.startswith("C ")})
    if len(kept) >= 2 and not any(c.startswith("C ") for c in cand):
        L.append("Rule 3: the combination of the kept changes (set r3c) has not run yet")
    if len(cand) > 1:
        L += ["", "Rule 4, leave one development set out: config with the largest mean Delta over the other six (where a change does not apply,"
              " VOUCH-2's Delta is used)"]
        X = {c: full(D, c) for c in cand if all((c, d) in D or (REF, d) in D for d in SETS)}
        wins = {c: 0 for c in X}
        for i, d in enumerate(SETS):
            m = {c: np.delete(x, i).mean() for c, x in X.items()}
            w = max(m, key=m.get)
            wins[w] += 1
            L.append(f"  without {d:9s}: " + "  ".join(f"{c} {m[c]:+.4f}" for c in X) + f"   -> {w}")
        L.append("  wins: " + ", ".join(f"{c} {n}" for c, n in wins.items()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
