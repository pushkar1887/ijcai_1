"""Plan 5.14, step 0b-3, added after E2 and its diagnosis (not part of E2's test, which stays as it ran): LBNL at a promise its folds can
reach. With 8 training worlds per fold the limit of T1 at 0.10 is infinite (1/(K+1) = 0.111); 0.125 is the smallest stored promise above
it. Read from E2's saved files only (data/proc/e2/), with E2's own scoring (caf/exp/e2_test.py): per method, false blame and right at that
promised limit. E2's comparison at measured false blame 0.10 is unchanged.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e2_lbnl_reachable.py      -> caf/results/e2/e2_lbnl_0125.txt
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e2_test as t  # noqa: E402

OUT = ROOT / "caf" / "results" / "e2" / "e2_lbnl_0125.txt"
AT = bench.ALPHAS.index(0.125)


def main():
    D = t.load("lbnl")
    for d in D.values():
        d["world_id"] = d["name"].astype(int)
    G = t.groups(D)
    S = {m: [t.lbnl(D, q) for q in qs] for m, qs in G.items()}
    L = [__doc__.splitlines()[0], "", f"== LBNL at the promise 0.125 (added afterwards): {S['VOUCH'][0][0].shape[1]} equipment-fault cases, "
         f"{S['VOUCH'][0][1].shape[1]} supply-air bias cases =="]
    for m, s in S.items():                                                  # learned: mean of the 3 seeds, as in E2
        v = np.mean([[F[AT].mean(), R[AT].mean(), F[t.PROMISED].mean(), R[t.PROMISED].mean()] for F, R in s], 0)
        L.append(f"  {m:36s} promised limit 0.125: false blame {v[0]:.3f}, right {v[1]:.3f}   (at 0.10, E2: false blame {v[2]:.3f}, right {v[3]:.3f})")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
