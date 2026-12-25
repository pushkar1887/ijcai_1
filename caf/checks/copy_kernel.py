"""Plan 5.13, report 4 [FLAG]: does the copy check (R4-A, caf/fields/copycheck.py) give the same numbers on another CPU? DEVELOPMENT data only
(DSADS, persons 1 and 2, the healthy recordings; no fault, no fit, no outcome).

Found 2026-12-25: report 4's folds of DSADS and REALDISP were not bit-equal to sweep r4a's, both from GitHub runs on different runners. On
wearables the search runs on float32 dot products over a person's whole recording (copycheck._fast); where two stretches match almost equally
well, the CPU's matrix-product kernel decides which one is the best match. This script runs the search and the synchronised evidence of every
window of the persons' ten signals in three child processes, with this machine's OpenBLAS kernel twice and with OPENBLAS_CORETYPE=Sandybridge
once (another kernel that every x86-64 CPU with AVX can run), and counts what changes.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\copy_kernel.py      -> caf/results/diag4/copy_kernel.txt
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "caf" / "results" / "diag4" / "copy_kernel.txt"
DATA, PERSONS = "dsads", 2                                                  # the first two persons of the set
RUNS = (("this machine's kernel", None), ("this machine's kernel again", None), ("Sandybridge", "Sandybridge"))


def child(out):
    """Search results and evidence of every window of the first PERSONS persons, saved to out (.npz)."""
    sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
    import dev2
    from caf.fields import copycheck
    try:
        from threadpoolctl import threadpool_info
        core = ", ".join(str(d.get("architecture")) for d in threadpool_info() if d.get("internal_api") == "openblas")
    except ImportError:
        core = "unknown"
    I = dev2.get(DATA, 0, copy=True).I
    res = {"core": np.array(core)}
    for p in sorted(I.X)[:PERSONS]:
        S, t = I._streams(p), np.arange(len(I.F[p][0][0])) * I.L
        st = [copycheck.search(x, I.L, t) for x in S]
        for key in ("s1", "s2"):
            res[f"{p}_{key}"] = np.stack([s[key] for s in st])
        res[f"{p}_ev"] = copycheck.evidence(S, np.repeat(np.arange(I.M), 2), I.L, t, st)
        res[f"{p}_size"] = np.array([len(S), len(t), I.L, len(S[0])])
    np.savez(out, **res)


def compare(A, B, L, name):
    for p in sorted({k.split("_")[0] for k in A if k[0].isdigit()}):
        ea, eb = A[f"{p}_ev"], B[f"{p}_ev"]
        fin = np.isfinite(ea) & np.isfinite(eb)
        de, n = np.abs(ea - eb)[fin], ea.size
        s1, s2 = int((A[f"{p}_s1"] != B[f"{p}_s1"]).sum()), int((A[f"{p}_s2"] != B[f"{p}_s2"]).sum())
        L.append(f"   {name}, person {p}: best match differs in {s1} of {n} windows x signals ({s1 / n:.4f}), second match in {s2} "
                 f"({s2 / n:.4f}); evidence differs in {int((de > 0).sum())} ({(de > 0).sum() / n:.4f}), by more than 0.1 in "
                 f"{int((de > 0.1).sum())}, at most {de.max() if de.size else 0.0:.3f} (the cap is {np.log(1000):.3f})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    L = [__doc__.splitlines()[0], __doc__.splitlines()[1], ""]
    with tempfile.TemporaryDirectory() as tmp:
        R = []
        for i, (name, core) in enumerate(RUNS):
            env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_CORETYPE"} | ({"OPENBLAS_CORETYPE": core} if core else {})
            f, t0 = Path(tmp) / f"run{i}.npz", time.time()
            subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", str(f)], env=env, check=True)
            with np.load(f) as z:                                           # read whole: on Windows an open .npz keeps the folder
                R.append({k: z[k] for k in z.files})
            L.append(f"run {i + 1}, {name}: OpenBLAS core {R[-1]['core']}, {time.time() - t0:.0f} s")
        for p in sorted({k.split("_")[0] for k in R[0] if k[0].isdigit()}):
            g, w, Lw, n = R[0][f"{p}_size"]
            L.append(f"person {p}: {g} signals, {w} windows of {Lw} samples, a recording of {n} samples")
        L.append("")
        compare(R[0], R[1], L, "the same kernel twice")
        compare(R[0], R[2], L, "the other kernel")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main()
