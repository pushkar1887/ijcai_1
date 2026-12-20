"""E0, safety check for the score and the gate (plan 5.3): several plant sensors move together, which is a world change. Who gets blamed?

Normal TEP runs that no fit has seen; n sensors shift by 6 or 20 SD at hour 8 with random signs and stay there. Share of runs with any blame
within 8 hours at the promise 0.125, for one fit and for the exact version (every fit agrees). DEVELOPMENT data.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0_shared.py [--folds 0 1]     -> caf/results/e0/shared.txt
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, core  # noqa: E402
from caf.fields import tep  # noqa: E402

K = dict(kinds=("between", "floor", "shape"), wait=2, windows=(1, 4, 8))
OPT = {"ratio, strict gate": core.Options(**K, contrast=False), "ratio, clear gate .5": core.Options(**K, contrast=False, clear=.5),
       "ratio, no gate": core.Options(**K, contrast=False, gate=False), "contrast, strict gate": core.Options(**K)}
N, SIZE, A = (0, 1, 2, 3, 10), (6.0, 20.0), 0.125

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[0, 1])
    ar = ap.parse_args()
    B = bench.TepBench(reps=1)
    T, hit = B.T, {}
    i = np.flatnonzero((T.f == 0) & (T.r > 40))
    free = np.setdiff1d(np.arange(tep.J), tep.EDGE)
    for k in ar.folds:
        tr, _ = B.worlds(k)
        fd, V = B.field(tr), {}
        for name, o in OPT.items():
            V[name] = core.Vouch(fd, tr, o)
            print("fold", k, name, "fitted", flush=True)
        g = np.random.default_rng([41, k])
        for n in N:
            for s in SIZE if n else (0.0,):
                for _ in range(4 if n else 1):
                    js = np.stack([g.choice(free, max(n, 1), replace=False) for _ in i])
                    Z = T.Z[i].copy()
                    for r in range(len(i)):
                        for j in js[r][:n]:
                            Z[r, 8 * tep.H:, j] += s * g.choice([-1, 1])
                    b = T.batch(i, {j: Z[:, :, j] for j in np.unique(js)}) if n else T.batch(i)
                    for name, v in V.items():
                        S = v.scores(b, ("one", "all"))
                        for u in ("one", "all"):
                            t, _ = core.first_blame(S[u], v.cut(A, u), np.full(len(i), 7), 8)
                            hit.setdefault((name, u, n, s), []).append((t >= 0).mean())
    L = [f"TEP development data, normal runs, folds {ar.folds}, promise {A}. Share of runs where somebody is blamed after n sensors moved together.",
         "n = 1 is one sensor alone (a real fault, for comparison). Cells: shift of 6 SD / 20 SD.", f"{'score':24s}{'use':5s}{'none':>7s}" + "".join(f"{f'n = {n}':>14s}" for n in N[1:])]
    for name in OPT:
        for u in ("one", "all"):
            m = lambda n, s: np.mean(hit[name, u, n, s])                    # noqa: E731
            L.append(f"{name:24s}{u:5s}{m(0, 0.0):7.2f}" + "".join(f"{m(n, 6.0):8.2f} /{m(n, 20.0):4.2f}" for n in N[1:]))
    txt = "\n".join(L)
    (ROOT / "caf" / "results" / "e0" / "shared.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
