"""E0, are the learned baselines alive on the plant? Same models, easy case: the plant runs normally, one sensor gets a 4 to 10 SD bias,
noise of 1.5 or 3 SD, or a single-reading spike per hour. Limit: 90% quantile of the peaks of normal runs. DEVELOPMENT data, fold 0, seed 0.
Then the same limit on unseen process faults without any broken sensor.   Run: .venv\\Scripts\\python -I caf\\exp\\e0_sane.py -> caf/results/e0/sane.txt"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, core, recipe  # noqa: E402
from caf.baselines import classic, learned as ln  # noqa: E402
from caf.data import faults  # noqa: E402
from caf.fields import tep  # noqa: E402

B = bench.TepBench(reps=1)
T, H = B.T, tep.H
tr, te = B.worlds(0)
fd = B.field(tr)
fd.faulty = bench.faulty_windows(B, 0, tr, ln.Supervised.KINDS)
normal = np.flatnonzero((T.f == 0) & (T.r > 40))
world = np.flatnonzero(np.isin(T.f, te) & (T.r > 40) & (T.live >= 16))
M = {}
for b in (classic.Simple(), classic.Reconstruct("reg"), ln.UnivarAE(0), ln.GDN(0), ln.Supervised(0)):
    m = b.fit(fd, tr)
    M[b.name] = lambda x, b=b, m=m: core.hold(np.where(x["ok"][..., None], b.score(fd, m, x), 0.0), 2)        # hours after a trip count for nobody
v = core.Vouch(fd, tr, recipe.PLANT)
M["VOUCH (one fit)"] = lambda x: v.score(x, "one")
g, case = np.random.default_rng(5), {}
for name in ("bias", "noise", "spike"):
    Z, js = T.Z[normal].copy(), []
    for rep in range(4):
        Y, j = T.Z[normal].copy(), g.choice(np.setdiff1d(np.arange(tep.J), tep.EDGE), len(normal))
        for r in range(len(normal)):
            Y[r, :, j[r]] = faults.held(Y[r, :, j[r]], *T.hold[j[r]], name, g, "large", 8 * H, Y.shape[1], H, 8 * H, 4 * H)[0]
        js.append((T.batch(normal, {k: Y[:, :, k] for k in np.unique(j)}), j))
    case[name] = js
L = [__doc__.split("Run:")[0].strip(), "", f"{'method':36s}" + "".join(f"{f'{n}: right name':>20s}" for n in case) + f"{'blame, normal':>16s}{'blame, unseen process fault':>30s}"]
for n, f in M.items():
    p = f(T.batch(normal)).max((1, 2))
    c = np.quantile(p, .9)
    row = []
    for js in case.values():
        ok = []
        for b, j in js:
            t, nm = core.first_blame(f(b), c, np.full(len(normal), 7), 8)
            ok.append((t >= 0) & nm[np.arange(len(j)), j] & (nm.sum(1) == 1))
        row.append(np.mean(ok))
    L.append(f"{n:36s}" + "".join(f"{x:20.2f}" for x in row) + f"{np.mean(p > c):16.2f}{np.mean(f(T.batch(world)).max((1, 2)) > c):30.2f}")
txt = "\n".join(L)
(ROOT / "caf" / "results" / "e0" / "sane.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
