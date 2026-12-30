"""Round 5 (plan 5.14, card): on multi-mode TEP, E3's arms around B3 and B4 depend on the runner's BLAS kernel (development data only).

Three GitHub runs of the plant's linear E3 arms: E3's (run 52028821093, data/proc/e3), round 5's (52481938250, data/proc/e3r5) and a third,
kept apart for this check (52515843340, data/proc/r5_gh/52515843340_diag/, which logs every job's CPU and OpenBLAS kernel; dev2.yml at
60a7c87). One GitHub job per fold, so every fold lands on its own runner: AMD EPYC 7763 (OpenBLAS kernel Haswell) or Intel Xeon 8573C and AMD
EPYC 9V45 / 9V74 (SkylakeX). Shown: per fold, which runs agree bit for bit (the arms all three files hold); then every arm's net right at equal
false blame and its false blame at the promised limit, round 5's run against the third.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\plant_kernel.py      -> caf/results/e3/plant_kernel.txt
"""
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1_test as t  # noqa: E402

E3, R5 = ROOT / "data" / "proc" / "e3", ROOT / "data" / "proc" / "e3r5"
RUN3 = ROOT / "data" / "proc" / "r5_gh" / "52515843340_diag"
OUT = ROOT / "caf" / "results" / "e3" / "plant_kernel.txt"
ALPHA = 0.10


def same(a, b):
    return all(np.array_equal(a[k][q], b[k][q]) for q in a["code"] if q in b["code"] for k in ("code", "null", "false"))


def main():
    L = [__doc__.splitlines()[0], ""]
    kern = {}
    for line in (RUN3 / "run.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"run \((\d+)\)\t.*blas: \[\('openblas', '(\w+)'", line)
        if m:
            kern[int(m.group(1))] = m.group(2)
    rows, fs = [], sorted(R5.glob("plant_linear_*_*.pkl"))
    for job in sorted(kern):
        for f in (RUN3 / f"dev2-plant-e3r5linear-{job}").rglob("plant_linear_*.pkl"):
            c, a, r = (pickle.loads(p.read_bytes()) for p in (f, E3 / f.name, R5 / f.name))
            rows.append((f.name, job, kern[job], same(a, r), same(c, a), same(c, r)))
    L.append("Per fold (run 3's kernel; E3 = E3's run, r5 = round 5's run):")
    for nm, job, k, er, ce, cr in sorted(rows):
        L.append(f"  {nm:22s} job {job:2d} {k:9s} E3 = r5 {er!s:5s}  run 3 = E3 {ce!s:5s}  run 3 = r5 {cr!s:5s}")
    d = [x for x in rows if not x[3]]
    L += [f"Folds where E3 and r5 differ: {len(d)}; run 3 equals one of the two on {sum(x[4] or x[5] for x in d)}, neither on "
          f"{sum(not (x[4] or x[5]) for x in d)}. Folds where they agree: {len(rows) - len(d)}; run 3 differs from both on "
          f"{sum(not x[4] for x in rows if x[3])}.",
          "At most two outcomes per fold in three runs, and the round-5 code repeats E3's file wherever the runner matches: the code is "
          "deterministic, the kernel decides.", "",
          f"Every arm, round 5's run against run 3 (all 25 folds; large single faults, stuck left out; promise {ALPHA}):"]
    A = bench.stack([pickle.loads(p.read_bytes()) for p in fs])
    C = bench.stack([pickle.loads(next(RUN3.rglob(p.name)).read_bytes()) for p in fs])
    i, s, n = bench.ALPHAS.index(ALPHA), bench.select(A), len(np.unique(A["world"]))
    assert (s == bench.select(C)).all() and len(rows) == len(fs)
    for q in sorted(A["code"]):
        va, vc = (t.at_equal(*t.per_world(o, q, s), np.arange(n), ALPHA) for o in (A, C))
        fa, fc = (bench.by_world(o["false"][q][i].astype(float), o["world"])[1].mean() for o in (A, C))
        L.append(f"  {q[0] + (' (own threshold)' if q[1] == 'own' else ''):34s} net right at equal false blame {va:.5f} / {vc:.5f} ({vc - va:+.5f}); false blame at the limit {fa:.4f} / {fc:.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
