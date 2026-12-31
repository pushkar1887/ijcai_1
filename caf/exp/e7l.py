"""E7L (plan 10, written down on 2026-12-31 before any of the locked sets is read for it; Pushkar's go): E7 once on the locked round-2 test sets
Luo 2020 (wearables), the hydraulic rig (plant) and VitalDB (ICU), with E1R's folds and benches (caf/exp/e1r2.py, get; the copy numbers on).

The changes and the sensors each one moves come from the labels and the raw numbers alone, before either method is fitted:
  Luo      E7's wearables rule unchanged (caf/exp/e7.py, imu_cases); a window's label is the walking surface of its trial (Luo et al. 2020,
           Table 3: caf/exp/e8.py, surface; the calibration trials 1 to 3 are none)
  rig      E7's wearables rule on the valve condition (profile.txt) and on each sensor's mean over its cycle, with blocks of RIG_BLOCK = 5
           cycles, two to a valve level of 10 cycles (rig_cases); window t covers cycle t + 1 of the run
  VitalDB  E7's ICU rule unchanged (caf/exp/e7.py, icu_cases): every event is a rhythm onset
VOUCH-3 ("V3", rule "all"; VitalDB split, rule "one") and B2, the count rule, are then fitted as in E1R-2 and E1R (e7.methods_on_changes),
and only the healthy runs are scored. Refused unless the tag e7l exists.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e7l.py <luo|hydraulic|vitaldb> [--procs 2] [--folds 0,1]
Outcomes: data/proc/e7l/<data>_e7l_0_<fold>.pkl (not in git). Scored by caf/exp/e7_test.py --locked -> caf/results/e7/e7l.txt.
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

import e1r  # noqa: E402
import e1r2  # noqa: E402
import e7  # noqa: E402

KEEP, TAG = ROOT / "data" / "proc" / "e7l", "e7l"
SETS = ("luo", "hydraulic", "vitaldb")
FIELD = {d: e1r2.FIELD[d] for d in SETS}
RIG_BLOCK = 5                                                               # cycles per block on the rig: two to a valve level of 10 cycles
_LUO = {}


# ------------------------------------------------------------------------------------------------ Luo
def surface_labels(info, n):
    """The walking surface of every sample of one person's recording (luo.person's info: trial_starts, trials), -1 for the calibration trials."""
    import e8
    y = np.full(n, -1, int)
    st = list(info["trial_starts"]) + [n]
    for t, a, b in zip(info["trials"], st[:-1], st[1:]):
        y[a:b] = e8.surface(t)
    return y


def luo_bench():
    """E1R-2's Luo bench (e1r2.get("luo")) and {person: surface per sample}, each person's recording read once."""
    if not _LUO:
        from caf.data import luo
        keep, person = {}, luo.person

        def once(p, L=256):
            if (p, L) not in keep:
                keep[p, L] = person(p, L)
            return keep[p, L]

        luo.person = once
        try:
            B = e1r2.get("luo")
        finally:
            luo.person = person
        ys = {p: surface_labels(info, len(x)) for (p, _), (x, info) in keep.items()}
        assert set(ys) == set(B.I.X) and all(len(ys[p]) == len(B.I.X[p]) for p in ys)
        _LUO.update(B=B, ys=ys)
    return _LUO["B"], _LUO["ys"]


# ------------------------------------------------------------------------------------------------ the rig
def rig_numbers(B):
    """Every window of every run of the rig's bench (runs x T1, flattened; window t covers cycle t + 1 of the run): each sensor's mean over its
    cycle (the raw signals), whether the window lies inside the run, and the valve condition of its cycle (-1 past the run's end); and T1."""
    from caf.bench_hyd import H, J
    R, T = B.X.shape[0], B.X.shape[1] // H
    m = B.X.reshape(R, T, H, J).mean(2)[:, 1:]
    t = np.arange(T - 1)[None]
    inside = t < (B.live - 1)[:, None]
    v = np.rint(B.cond[np.minimum(B.first[:, None] + 1 + t, len(B.cond) - 1), 1]).astype(int)
    return m.reshape(-1, J), inside.reshape(-1), np.where(inside, v, -1).reshape(-1), T - 1


def rig_rule(F, ok, lab, T1, n=RIG_BLOCK):
    """E7's wearables rule (caf/exp/e7.py, imu_rule) on the rig, one number per sensor: the spread of its cycle means inside stretches of one
    valve level, and the threshold over two neighbouring n-cycle blocks inside one stretch, over all of the rig's runs: sp (J,), tau (J,)."""
    J, S = F.shape[1], e7.stretches(lab, T1)
    dev = []
    for r, a, b, _ in S:
        g = F[r * T1 + a:r * T1 + b][ok[r * T1 + a:r * T1 + b]]
        if len(g):
            dev.append(np.abs(g - np.median(g, 0)))
    sp = np.median(np.concatenate(dev), 0)
    sp = np.where(sp > 1e-9, sp, 1e-9)
    null = [[] for _ in range(J)]
    for r, a, b, _ in S:
        for s in range(a, b - 2 * n + 1, n):
            for j in range(J):
                d = e7.shift((F[:, j:j + 1], None, ok), r * T1 + s, r * T1 + s + n, sp[j], n)
                if d is not None:
                    null[j].append(d)
    return sp, np.array([np.quantile(v, e7.q_of(J)) for v in null])


def rig_cases(B, k):
    """The valve steps in fold k's test runs, run numbers in the order of B.clean(k): at least RIG_BLOCK cycles of one level, then at least
    RIG_BLOCK of another, inside one run; a sensor moves if its median cycle mean shifts from A's last RIG_BLOCK cycles to B's first by more
    than tau."""
    from caf.bench_hyd import J
    F, ok, lab, T1 = rig_numbers(B)
    sp, tau = rig_rule(F, ok, lab, T1)
    _, i, _ = B._test_runs(k)
    pos = {int(x): n for n, x in enumerate(i)}
    out = []
    for r, s, b0, A, B_ in e7.imu_changes(lab, T1, RIG_BLOCK):
        if r not in pos:
            continue
        d = [e7.shift((F[:, j:j + 1], None, ok), r * T1 + s - RIG_BLOCK, r * T1 + b0, sp[j], RIG_BLOCK) for j in range(J)]
        if any(x is None for x in d):
            continue
        d = np.array(d)
        out.append(dict(run=pos[r], start=s, moved=d > tau, shift=d / tau, change=(int(B.world[r]), int(B.first[r]) + 1 + s, A, B_), gap=b0 - s))
    return out, tau


# ------------------------------------------------------------------------------------------------ the run
def bench_of(data):
    return luo_bench() if data == "luo" else (e1r2.get(data), None)


def changes(B, k, data, ys):
    if data == "luo":
        return e7.imu_cases(B, k, "luo", ys)
    return rig_cases(B, k) if data == "hydraulic" else e7.icu_cases(B)


def job(a):
    data, k = a
    p = KEEP / f"{data}_e7l_0_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0 = time.time()
    B, ys = bench_of(data)
    C, tau = changes(B, k, data, ys)                                        # before either method is fitted
    out = e7.methods_on_changes(B, k, C, tau, FIELD[data])
    p.write_bytes(pickle.dumps(out))
    w = out["world"]
    one = int((out["moved"].sum(1) == 1).sum())
    return f"{p.name}: {len(C)} changes, {one} one-sensor, {len(w)} healthy runs, {len(np.unique(w))} unseen worlds, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated folds (default: all); one GitHub job can take one fold")
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen(TAG) and fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
        raise SystemExit(f"no tag {TAG}: E7L is not written down and pushed, the locked sets stay closed")
    ks = [int(x) for x in ar.folds.split(",") if x.strip()] or list(range(e1r.FOLDS[ar.data]))
    if not set(ks) <= set(range(e1r.FOLDS[ar.data])):
        raise SystemExit(f"{ar.data} has folds 0 to {e1r.FOLDS[ar.data] - 1}, not {ks}")
    KEEP.mkdir(parents=True, exist_ok=True)
    J_ = [(ar.data, k) for k in ks]
    print(f"== e7l {ar.data}: folds {ks}; {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J_:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J_):
                print(x, flush=True)
