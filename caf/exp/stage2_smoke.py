"""Stage 2, step 1: the whole E1 pipeline on multi-mode TEP mode 1, which is NOT a test mode (plan 7.4: modes 2 to 6). It finds crashes and
nonsense before any test data are scored. Its numbers are not results.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\stage2_smoke.py run [--procs 5] [--learned]
                    .venv\\Scripts\\python -I caf\\exp\\stage2_smoke.py table          -> caf/results/stage2/smoke_mode1.txt
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, bench_fresh, recipe  # noqa: E402

KEEP, OUT, MODE = ROOT / "data" / "proc" / "stage2", ROOT / "caf" / "results" / "stage2" / "smoke_mode1.txt", 1
_B = {}


def get(mode):
    if mode not in _B:
        _B[mode] = bench_fresh.MmTepBench(mode)
    return _B[mode]


def job(a):
    what, k = a
    t0, B = time.time(), get(MODE)
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    if what == "vouch":
        M = {"VOUCH": bench.VouchMethod(fd, tr, recipe.PLANT)}
    elif what == "classic":
        from caf.baselines.classic import CLASSIC
        M = {m.name: bench.Method(m, fd, tr, None, wait=2) for m in CLASSIC}
    else:
        from caf.baselines import learned as ln
        fd.faulty = bench.faulty_windows(B, k, tr, ln.Supervised.KINDS)
        g = [list(tr[i::4]) for i in range(4)]
        M = {f"{c.name} s0": bench.Method(c(0), fd, tr, g, wait=2) for c in (ln.UnivarAE, ln.GDN, ln.Supervised)}
    r = bench.run(B, k, M)
    p = KEEP / f"smoke_mode{MODE}_{what}_{k}.pkl"
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {len(r['meta'])} cases, {len(np.unique(r['world']))} unseen faults, {time.time() - t0:.0f} s"


def table():
    L = [__doc__.splitlines()[0], "Development mode only. Same columns as the E0 tables: curve at 10% measured false blame; promised limit 0.10 and 0.125.", ""]
    for what in ("vouch", "classic", "learned"):
        fs = sorted(KEEP.glob(f"smoke_mode{MODE}_{what}_[0-9].pkl"))
        if not fs:
            continue
        o = bench.stack([pickle.loads(p.read_bytes()) for p in fs])
        s, sa, s2 = bench.select(o), bench.select(o, drop=()), bench.select(o, n=2, drop=())
        L.append(f"{what}: {len(fs)} folds, {len(np.unique(o['world']))} unseen faults, {len(o['meta'])} cases, clean runs {o['false'][next(iter(o['false']))].shape[1]}")
        for q in o["code"]:
            a = {x: i for i, x in enumerate(bench.ALPHAS)}
            fb = lambda i: bench.by_world(o["false"][q][i].astype(float), o["world"])[1].mean()                  # noqa: E731
            c2 = o["code"][q][a[.125], s2]
            L.append(f"  {q[0]:34s} {q[1]:4s} curve {bench.curve(o, q, s, (.1,))[0]:.3f} | .10: false {fb(a[.10]):.3f} net {bench.net(o, q, a[.10], s)[1].mean():.3f} | "
                     f".125: false {fb(a[.125]):.3f} net {bench.net(o, q, a[.125], s)[1].mean():.3f} all {bench.net(o, q, a[.125], sa)[1].mean():.3f} | two exact/part {(c2 == 2).mean():.2f}/{(c2 == 1).mean():.2f}")
        if what == "vouch":
            q = ("VOUCH", "all")
            L.append("  per fault kind, curve: " + ", ".join(f"{f} {bench.curve(o, q, bench.select(o, drop=(), only=(f,)), (.1,))[0]:.2f}" for f in sorted(set(o["fam"][o["meta"][:, 3] == 1]))))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("run", "table"))
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--learned", action="store_true")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    if ar.what == "table":
        table()
    else:
        J = [(w, k) for w in ("vouch", "classic") for k in range(5)]
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
        if ar.learned:
            print(job(("learned", 0)), flush=True)
