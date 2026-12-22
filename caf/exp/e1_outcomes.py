"""How VOUCH wins and fails in E1 (fresh data; description only, written after the E1 test): at the promised limit, the share of cases where a
method named nobody, only some of the broken sensors, exactly the broken ones, or a healthy one, per fault kind; VOUCH (exact; VTaC split)
against the best baseline of the E1 test, chosen by the same rule as there.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e1_outcomes.py      -> caf/results/e1/outcomes.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

import e1_test as t  # noqa: E402
from caf import bench  # noqa: E402
from e0_outcomes import rows  # noqa: E402

OUT = ROOT / "caf" / "results" / "e1" / "outcomes.txt"


def main():
    L = ["E1 outcomes at the promised limit, medium and large faults, fresh data (description, not a test).",
         "Columns: cases, then shares named nobody / only some of the broken / exactly the broken / a healthy sensor among them,",
         "then the same run without the fault (placebo): shares with a broken sensor named / with a healthy one named."]
    for d in ("plant", "dsads", "realdisp", "vtac"):
        M, W, n = t.curve_stats(d)
        al = t.ALPHA[d]
        every = np.arange(n)
        v = {k: t.value(W[k], every, al) for k in W}
        b = max((k for k in v if k != "VOUCH"), key=v.get)
        i = bench.ALPHAS.index(al)
        L += ["", f"{d}: {n} unseen worlds, promised limit {al}"]
        for k in ("VOUCH", b):
            o, q = M[k][0]
            fb = bench.by_world(o["false"][q][i].astype(float), o["world"])[1].mean()
            seed = " (seed 0 of 3)" if len(M[k]) > 1 else ""
            L += rows(o, q, i, f"{k}{seed}, false blame {fb:.3f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
