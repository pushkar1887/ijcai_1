"""E7 (plan 10, written down on 2026-12-31 before any code or run; Pushkar's go): real changes that move one sensor only, on the development
sets PAMAP2, DSADS and REALDISP (wearables), multi-mode TEP (plant) and VTaC (ICU), with round 5's folds and benches (caf/exp/dev2.py, get;
the copy numbers on).

The changes and the sensors each one moves come from the labels and the raw numbers alone, before either method is fitted (changes()):
  wearables  a change of activity inside a healthy run (imu_changes); an IMU moves if one of its five between numbers shifts from A's last 8
             windows to B's first 8 by more than at a share q of neighbouring 8-window blocks inside one activity (imu_rule, shift)
  plant      every healthy run (its process fault); a sensor moves if its hourly mean in the horizon leaves its normal running by more than
             in a share q of the 8-hour stretches of the mode's normal running (plant_rule)
  ICU        every true alarm; a channel moves if one of its seven inside numbers leaves its own calm stretch by more than a calm window does
             against the rest of its stretch in a share q of all of VTaC's true alarms (icu_rule)
q = 1 - 0.05 / M for M sensors. VOUCH-3 ("V3", rule "all"; ICU split, rule "one") and B2, the count rule, are then fitted as in round 5 and
E1, and only the healthy runs are scored: per cut of each method's grid, whether each healthy run has a blame, and each change's outcome
(bench.outcome with the moved sensors as "broken": 0 nobody blamed in its horizon, 1 or 2 only moved sensors, 3 another one).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e7.py <pamap2|dsads|realdisp|plant|vtac> [--procs 2] [--folds 0,1]
Outcomes: data/proc/e7/<data>_e7_<part>_<fold>.pkl (not in git). Scored by caf/exp/e7_test.py -> caf/results/e7/e7.txt.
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

from caf import bench, recipe  # noqa: E402
import dev2  # noqa: E402

KEEP = ROOT / "data" / "proc" / "e7"
SETS = ("pamap2", "dsads", "realdisp", "plant", "vtac")
BLOCK8, GAP, PURITY, CHANCE = 8, 8, 0.8, 0.05      # windows per block; most unlabelled windows between A and B; label share; chance mover
NIN, FLOOR = 7, 0.05                                # ICU: the inside numbers come first in an event's ins; the field's smallest spread


def q_of(M):
    """The share of comparable moments a shift must pass, so that a change that moves nothing shows a mover by chance about 5% of the time."""
    return 1 - CHANCE / M


def jobs(data):
    return [(data, "e7", p, k) for _, _, p, k in dev2.jobs(data, "e7")]


# ------------------------------------------------------------------------------------------------ wearables
def labels(data, people):
    """{person: activity per sample, -1 = none} from the loaders (REALDISP's 0 and PAMAP2's transient activities are none)."""
    from caf.data import fresh
    out = {}
    for p in people:
        if data == "pamap2":
            y = np.load(ROOT / "data" / "proc" / "pamap2" / f"subject{p}.npz")["y"].astype(int)
        elif data == "dsads":
            y = fresh.dsads(p)[1].astype(int)
        else:
            y = fresh.realdisp(f"subject{p}_ideal.log")[1].astype(int)
            y = np.where(y > 0, y, -1)
        out[p] = y
    return out


def window_labels(y, L, n):
    """The activity of at least PURITY of a window's L samples, else -1, for the n windows of a recording."""
    Y = np.asarray(y)[: n * L].reshape(n, L)
    out = np.full(n, -1, int)
    for i in range(n):
        v, c = np.unique(Y[i][Y[i] >= 0], return_counts=True)
        if len(c) and c.max() >= PURITY * L:
            out[i] = v[c.argmax()]
    return out


def stretches(lab, block):
    """[(run, first window, last window + 1, activity)]: the longest stretches of one activity inside one run (windows counted in the run)."""
    out = []
    for r in range(len(lab) // block):
        x, a = lab[r * block:(r + 1) * block], 0
        for t in range(1, block + 1):
            if t == block or x[t] != x[a]:
                if x[a] >= 0:
                    out.append((r, a, t, int(x[a])))
                a = t
    return out


def imu_changes(lab, block, n=BLOCK8):
    """[(run, start, first window of B, A, B)]: at least n windows of A, then at most GAP unlabelled windows, then at least n of another
    activity B, all in one run; the start is the first window after A. n = BLOCK8 (E7; E7L's rig: 5 cycles, caf/exp/e7l.py)."""
    S, out = stretches(lab, block), []
    for (r, a0, a1, A), (r2, b0, b1, B_) in zip(S[:-1], S[1:]):
        if r2 == r and A != B_ and a1 - a0 >= n and b1 - b0 >= n and b0 - a1 <= GAP:
            out.append((r, a1, b0, A, B_))
    return out


def shift(F, a, b, sp, n=BLOCK8):
    """Largest shift of one IMU's between numbers from the n windows at a to those at b (windows of the recording), in units of sp;
    None if either block has fewer than 4 judged windows. F = Imu.F[p][m]: (between (n, 5), inside, judged (n,))."""
    f, ok = F[0], F[2]
    x, y = f[a:a + n][ok[a:a + n]], f[b:b + n][ok[b:b + n]]
    if len(x) < 4 or len(y) < 4:
        return None
    return float(np.max(np.abs(np.median(y, 0) - np.median(x, 0)) / sp))


def imu_rule(I, labs, block):
    """Spread of every (IMU, number) inside activities and one threshold per IMU, over all of the set's people: sp (M, 5), tau (M,)."""
    M, S = I.M, {p: stretches(lab, block) for p, lab in labs.items()}
    dev = [[] for _ in range(M)]
    for p in labs:
        for r, a, b, _ in S[p]:
            for m in range(M):
                g = I.F[p][m][0][r * block + a:r * block + b][I.F[p][m][2][r * block + a:r * block + b]]
                if len(g):
                    dev[m].append(np.abs(g - np.median(g, 0)))
    sp = np.array([np.median(np.concatenate(d), 0) for d in dev])
    sp = np.where(sp > 1e-9, sp, 1e-9)
    null = [[] for _ in range(M)]
    for p in labs:
        for r, a, b, _ in S[p]:
            for s in range(a, b - 2 * BLOCK8 + 1, BLOCK8):
                for m in range(M):
                    d = shift(I.F[p][m], r * block + s, r * block + s + BLOCK8, sp[m])
                    if d is not None:
                        null[m].append(d)
    return sp, np.array([np.quantile(v, q_of(M)) for v in null])


def imu_cases(B, k, data, ys=None):
    """E7's wearables changes of fold k's test people; ys: {person: activity per sample}, else from labels() (E7L passes Luo's)."""
    from caf.fields.imu import BLOCK
    import e6
    I = B.I
    labs = {p: window_labels(y, I.L, len(I.F[p][0][0])) for p, y in (labels(data, list(I.X)) if ys is None else ys).items()}
    sp, tau = imu_rule(I, labs, BLOCK)
    out = []
    for p, at in e6.tested(B, k):
        for r, s, b0, A, B_ in imu_changes(labs[p], BLOCK):
            d = [shift(I.F[p][m], r * BLOCK + s - BLOCK8, r * BLOCK + b0, sp[m]) for m in range(I.M)]
            if any(x is None for x in d):
                continue
            d = np.array(d)
            out.append(dict(run=at + r, start=s, moved=d > tau, shift=d / tau, change=(int(p), A, B_), gap=b0 - s))
    return out, tau


# ------------------------------------------------------------------------------------------------ plant
def plant_rule(pre, J, H):
    """pre (faults, runs, samples, signals): the mode's normal running before every process fault. Median, spread and threshold of the hourly
    means of the J sensors; the comparable moments are the first and the second 8 hours (windows 0 to 7 and 8 to 15, window t = hour t + 1)."""
    hm = pre[..., :J].reshape(*pre.shape[:2], -1, H, J).mean(3)
    flat = hm.reshape(-1, J)
    mu = np.median(flat, 0)
    sp = np.median(np.abs(flat - mu), 0)
    sp = np.where(sp > 1e-9, sp, 1e-9)
    z = np.abs(hm - mu) / sp
    null = np.concatenate([z[:, :, 1:9].max(2).reshape(-1, J), z[:, :, 9:17].max(2).reshape(-1, J)])
    return mu, sp, np.quantile(null, q_of(J), axis=0)


def plant_cases(B, k):
    from caf.bench_fresh import H, J
    P, i, _ = B._test_runs(k)
    mu, sp, tau = plant_rule(B.pre, J, H)
    out = []
    for n, x in enumerate(i):
        f, r = int(P.world[x]), int(P.run[x])
        live = int(P.live[x])
        T = [t + 1 for t in range(B.horizon) if t + 1 < live]              # the judged windows of the horizon, as hours
        if not T:
            continue
        m = B.post[B.faults.index(f), r, :, :J].reshape(-1, H, J).mean(1)
        d = (np.abs(m[T] - mu) / sp).max(0)
        out.append(dict(run=n, start=0, moved=d > tau, shift=d / tau, change=(f, r)))
    return out, tau


# ------------------------------------------------------------------------------------------------ ICU
def icu_stat(x, calm):
    """Largest distance of a channel's inside numbers x (NIN,) from the median of its calm windows calm (w, NIN), in units of their median
    distance (at least FLOOR); only numbers with a value and at least 4 calm values; None if no number qualifies (the channel is absent)."""
    ok = np.isfinite(x) & (np.isfinite(calm).sum(0) >= 4)
    if not ok.any():
        return None
    c = calm[:, ok]
    med = np.nanmedian(c, 0)
    s = np.maximum(np.nanmedian(np.abs(c - med), 0), FLOOR)
    return float(np.max(np.abs(x[ok] - med) / s))


def icu_rule(E):
    """One threshold per channel: every calm window of every true alarm against the other windows of its stretch."""
    null = [[] for _ in range(4)]
    for e in E:
        C = np.asarray(e["calm_in"], float)[:, :, :NIN]
        for w in range(len(C)):
            rest = np.delete(C, w, 0)
            for c in range(4):
                d = icu_stat(C[w, c], rest[:, c])
                if d is not None:
                    null[c].append(d)
    return np.array([np.quantile(v, q_of(4)) for v in null])


def icu_cases(B):
    tau, out, n = icu_rule(B.E), [], 0
    for w in B.te:                                                          # the order of VtacBench.clean
        for e in B.ev[w]:
            ins, C = np.asarray(e["clean"]["alarm"][1], float)[:, :NIN], np.asarray(e["calm_in"], float)[:, :, :NIN]
            d = [icu_stat(ins[c], C[:, c]) for c in range(4)]
            here = np.array([x is not None for x in d])
            d = np.array([np.nan if x is None else x for x in d])
            out.append(dict(run=n, start=0, moved=here & (np.nan_to_num(d) > tau), present=here, shift=d / tau, change=(int(w), e["event"])))
            n += 1
    return out, tau


def changes(B, k, data):
    f = dev2.FIELD[data]
    return plant_cases(B, k) if f == "plant" else icu_cases(B) if f == "icu" else imu_cases(B, k, data)


# ------------------------------------------------------------------------------------------------ the run
def methods_on_changes(B, k, C, tau, f):
    """VOUCH-3 ("V3", rule "all"; ICU split, rule "one") and B2, the count rule, fitted on fold k's training worlds as in round 5 and E1 (E7)
    or E1R-2 and E1R (E7L, caf/exp/e7l.py); only the healthy runs are scored: per cut of each method's grid whether each healthy run has a
    blame, and each change's outcome (bench.outcome with the moved sensors as "broken"). C, tau: changes() of the same fold, made before."""
    from caf.baselines.classic import Count
    icu = f == "icu"
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    v3, nrel = recipe.V3[f]
    fd.nrel, fd.joint_rows = nrel, "patient"                                # as dev2.job's make(); only fit() reads them
    M = {"V3": bench.VouchMethod(fd, tr, v3, split=icu, uses=("all",))}
    fd.nrel, fd.joint_rows = 1, "patient"
    M["B2"] = bench.Method(Count(), fd, tr, [list(tr[i::5]) for i in range(5)] if icu else None, wait=0 if icu else 2)    # as E1's classic run
    cb, world = B.clean(k)
    run = np.array([c["run"] for c in C], int)
    start = np.array([c["start"] for c in C], int)
    moved = np.array([c["moved"] for c in C], bool).reshape(len(C), len(tau))     # tau: one threshold per sensor
    out = dict(world=world, changes=[{x: v for x, v in c.items() if x != "moved"} for c in C], moved=moved, tau=tau, cuts={}, false={}, code={})
    for n, m in M.items():
        S0 = m.scores(cb)
        for u in getattr(m, "uses", ("one",)):
            cs, S = bench.cut_grid(m, u), S0[u]
            out["cuts"][n, u] = cs
            out["false"][n, u] = S.max((1, 2))[None] > cs[:, None]
            out["code"][n, u] = (np.stack([bench.outcome(S[run], x, moved, start, B.horizon)[0] for x in cs]) if len(C)
                                 else np.zeros((len(cs), 0), np.int8))
    return out


def job(a):
    data, _, part, k = a
    p = KEEP / f"{data}_e7_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), dev2.get(data, part, copy=True)
    C, tau = changes(B, k, data)                                            # before either method is fitted
    out = methods_on_changes(B, k, C, tau, dev2.FIELD[data])
    p.write_bytes(pickle.dumps(out))
    w = out["world"]
    one = int((out["moved"].sum(1) == 1).sum())
    return f"{p.name}: {len(C)} changes, {one} one-sensor, {len(w)} healthy runs, {len(np.unique(w))} unseen worlds, {time.time() - t0:.0f} s"

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all); one GitHub job can take one")
    ar = ap.parse_args()
    KEEP.mkdir(parents=True, exist_ok=True)
    J_ = jobs(ar.data)
    if ar.folds.strip():
        sel = [int(x) for x in ar.folds.split(",") if x.strip()]
        if not set(sel) <= set(range(len(J_))):
            raise SystemExit(f"{ar.data} has jobs 0 to {len(J_) - 1}, not {sel}")
        J_ = [J_[i] for i in sel]
    print(f"== e7 {ar.data}: {len(J_)} jobs {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J_:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J_):
                print(x, flush=True)
