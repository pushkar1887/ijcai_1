"""The three main tests of plan 9.3, corrected together (Holm), from the result files of E1, E2 and E8.

p(E1) = the second smallest of its field p-values (it needs two of three fields); p(E2) = as written by e2_test.py (the larger of HuGaDB and
LBNL); p(E8) = as written by e8_test.py (the second smallest of its field p-values). All one-sided, from resamples of worlds.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\main_tests.py      -> caf/results/main_tests.txt
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "caf" / "results"


def holm(p, alpha=0.05):
    """{name: p} -> {name: (adjusted p, rejected)}."""
    order, out, run = sorted(p, key=p.get), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return {k: (out[k], out[k] <= alpha) for k in p}


def main():
    p, L = {}, [__doc__.splitlines()[0], ""]
    t = (R / "e1" / "e1.txt").read_text(encoding="utf-8") if (R / "e1" / "e1.txt").exists() else ""
    f = sorted(float(x) for x in re.findall(r"FIELD \w+: .*?one-sided p (\S+)", t))
    if len(f) == 3:
        p["E1"] = f[1]
    for e in ("e2", "e8"):
        t = (R / e / f"{e}.txt").read_text(encoding="utf-8") if (R / e / f"{e}.txt").exists() else ""
        m = re.search(r"main test: .*one-sided p (\S+)", t)
        if m:
            p[e.upper()] = float(m[1])
    if not p:
        L.append("no main test has its result yet")
    for k, (a, r) in holm(p).items() if p else []:
        L.append(f"{k}: p {p[k]:.4f}, Holm-adjusted {a:.4f} -> {'holds' if r else 'does not hold'} at 0.05")
    if len(p) < 3:
        L.append(f"(only {', '.join(p) or 'none'} of E1, E2, E8 so far; the correction is final only with all three)")
    (R / "main_tests.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
