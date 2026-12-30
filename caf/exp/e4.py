"""E4 (plan 10, written down on 2026-12-30 before any code or run): when does VOUCH's promise hold? VOUCH-3 on the seven development sets,
false blame on the healthy runs of the test worlds only (no fault cases are needed).

    what = k     (a) and (c): per fold of round 5, K training worlds drawn at random (3 draws; K = all once), the "all" rule and the "one" fit;
                 on multi-mode TEP the K = all fit also scores the same fold's test faults in the other four modes ((b), new mode)
    what = act   (b), new activity: DSADS fitted on activities 1 to 12 of the training people, scored on the left-out person's 1 to 12 and 13 to 19

E4L (plan 10, written down on 2026-12-30 before the run): what = k on the locked round-2 sets (Luo 2020, the hydraulic rig, VitalDB) with
E1R-2's benches (caf/exp/e1r2.py, get); K = all repeats E1R-3's "V3 check" (data/proc/e1r3/). Refused unless the tag e4l exists.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e4.py <dsads|realdisp|plant|pamap2|tep|cinc|vtac|luo|hydraulic|vitaldb> [k|act] [--procs 2] [--folds 0,1]
Outcomes: data/proc/e4/<data>_<what>_<part>_<fold>.pkl (not in git). Tables and the test: caf/exp/e4_test.py -> caf/results/e4/e4.txt.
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

KEEP = ROOT / "data" / "proc" / "e4"
R5DIR = ROOT / "data" / "proc" / "dev2"
SETS = ("dsads", "realdisp", "plant", "pamap2", "tep", "cinc", "vtac")
LOCKED, TAG = ("luo", "hydraulic", "vitaldb"), "e4l"                        # E4L
ALPHA = {"dsads": 0.125, "realdisp": 0.10, "plant": 0.10, "pamap2": 0.125, "tep": 0.125, "cinc": 0.125, "vtac": 0.10,
         "luo": 0.10, "hydraulic": 0.10, "vitaldb": 0.10}
E1R3 = ROOT / "data" / "proc" / "e1r3"
DRAWS = 3
ICU_K = (5, 10, 20, 50, 100)
OTHER_K = (5, 10, 20)
OFFSET = 1000                                                               # world id of a fault of another mode: OFFSET * mode + fault


def field_of(data):
    if data in LOCKED:
        import e1r2
        return e1r2.FIELD[data]
    import dev2
    return dev2.FIELD[data]


def ks(data, n):
    """The values of K below all for a fold with n training worlds (ICU: n records, K = limit-setting half)."""
    if field_of(data) == "icu":
        return [K for K in ICU_K if 2 * K < n]
    return [K for K in OTHER_K if K < n]


def jobs(data, what="k"):
    if what == "act":
        if data != "dsads":
            return []
        return [(data, "act", 0, k) for k in range(8)]
    if data in LOCKED:
        import e1r
        return [(data, "k", 0, k) for k in range(e1r.FOLDS[data])]
    import dev2
    return [(data, "k", p, k) for _, _, p, k in dev2.jobs(data, "r5")]


def draw(data, part, k, K, d, tr):
    g = np.random.default_rng([4, (SETS + LOCKED).index(data), part, k, K, d])
    if field_of(data) == "icu":                                             # split: first half fits, second sets the limit; random order
        return [int(x) for x in g.permutation(np.asarray(tr))[: 2 * K]]
    pick = set(g.choice(len(tr), K, replace=False).tolist())
    return [w for i, w in enumerate(tr) if i in pick]


def score(fd, sub, opt, icu, batches):
    """VOUCH-3 on the worlds sub; for every named batch of healthy runs: peaks and false blame at the four alphas, per use."""
    m = bench.VouchMethod(fd, sub, opt, split=icu, uses=("one",) if icu else ("one", "all"))
    cut = {u: np.array([m.cut(a, u) for a in bench.ALPHAS]) for u in m.uses}
    out = {}
    for name, (b, world) in batches.items():
        S = m.scores(b)
        pk = {u: S[u].max((1, 2)) for u in m.uses}
        out[name] = dict(world=np.asarray(world), peak=pk, false={u: pk[u][None] > cut[u][:, None] for u in m.uses})
    return out, cut, len(m.peaks)


def plant_ext(Ba, k, modes):
    """Ba's fold-k plant object with the healthy test runs of the same fold's test faults in other modes appended (world OFFSET * mode +
    fault), standardised by Ba's normal running of its training faults, as Ba._fold does. Nothing of Ba's own runs changes."""
    from caf.bench_fresh import EDGE, H, J, MmPlant, MmTepBench
    tr, _ = Ba.worlds(k)
    ti = [Ba.faults.index(f) for f in tr]
    ref = Ba.pre[ti, : Ba.TRAIN].reshape(-1, Ba.pre.shape[-1])
    mu, sd = ref.mean(0), ref.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    F, R = len(Ba.faults), Ba.R
    Z = [Ba.pre[ti, : Ba.TRAIN].reshape(-1, *Ba.pre.shape[2:]), Ba.post.reshape(-1, *Ba.post.shape[2:])]
    n0 = len(ti) * Ba.TRAIN
    world = [np.zeros(n0, int), np.repeat(Ba.faults, R)]
    run = [np.tile(np.arange(Ba.TRAIN), len(ti)), np.tile(np.arange(R), F)]
    live = [np.full(n0, 24), Ba.live.reshape(-1)]
    for b in modes:
        Bb = MmTepBench(b, kinds=Ba.kinds)
        for f in Bb.worlds(k)[1]:
            fi = Bb.faults.index(f)
            Z.append(Bb.post[fi, Ba.TRAIN:])
            world.append(np.full(R - Ba.TRAIN, OFFSET * b + f)), run.append(np.arange(Ba.TRAIN, R)), live.append(Bb.live[fi, Ba.TRAIN:])
        del Bb
    Z, world, run, live = (np.concatenate(Z) - mu) / sd, np.concatenate(world), np.concatenate(run), np.concatenate(live)
    ok = np.arange(1, 24)[None] < live[:, None]
    P = MmPlant(Z, world, ok, H, J, world == 0, edge=EDGE, live=live)
    P.run = run
    return P


def repeat(data, part, k, res):
    """K = all against round 5's "V3 check" (E4L: E1R-3's) of the same fold: number of false-blame outcomes that differ at the four alphas, or None."""
    p = E1R3 / f"{data}_vouch_0_{k}.pkl" if data in LOCKED else R5DIR / f"{data}_r5_{part}_{k}.pkl"
    if not p.exists():
        return None
    o = pickle.loads(p.read_bytes())
    u = "one" if field_of(data) == "icu" else "all"
    old = o["false"][("V3 check", u)][: len(bench.ALPHAS)]
    new = res["same"]["false"][u]
    if old.shape != new.shape or not np.array_equal(o["world"], res["same"]["world"]):
        return -1
    return int((old != new).sum())


def job_k(data, part, k):
    if data in LOCKED:
        import e1r2
        B = e1r2.get(data)                                                  # E1R-2's bench with the copy numbers, as E1R-3's "V3 check"
    else:
        import dev2
        B = dev2.get(data, part, copy=True)
    tr, te = B.worlds(k)
    icu = field_of(data) == "icu"
    opt, nrel = recipe.V3[field_of(data)]
    rows = []
    for K in ks(data, len(tr)) + ["all"]:
        for d in (range(DRAWS) if K != "all" else [0]):
            sub = list(tr) if K == "all" else draw(data, part, k, K, d, tr)
            ext = data == "plant" and K == "all"
            if hasattr(B, "_p"):
                B._p = {}
            if ext:
                B._p = {k: plant_ext(B, k, [m for m in (2, 3, 4, 5, 6) if m != part])}
            if K != "all":
                orig = type(B).worlds.__get__(B)
                B.worlds = lambda kk, _s=sub, _t=te, _k=k, _o=orig: (list(_s), list(_t)) if kk == _k else _o(kk)
            try:
                fd = B.field(sub)
                fd.nrel = nrel
                batches = {"same": B.clean(k)}
                if ext:
                    P = B._p[k]
                    for m in (2, 3, 4, 5, 6):
                        i = np.flatnonzero((P.world // OFFSET) == m) if m != part else []
                        if len(i):
                            batches[f"mode {m}"] = (P.batch(i), P.world[i])
                res, cut, nlim = score(fd, sub, opt, icu, batches)
            finally:
                if "worlds" in B.__dict__:
                    del B.worlds
                if hasattr(B, "_p"):
                    B._p = {}
            rows.append(dict(K=K, draw=d, nfit=len(sub), nlimit=nlim, cut=cut, res=res, rep=repeat(data, part, k, res) if K == "all" else None))
    return rows


def job_act(k):
    """DSADS, (b) new activity: activities 1 to 12 of the 7 training people teach; the left-out person's 1 to 12 ("same") and 13 to 19 ("new")."""
    from caf.data import fresh
    from caf.fields import imu
    people = list(fresh.DSADS["people"])
    p = people[k]
    X = {}
    for q in people:
        x, a = fresh.dsads(q)
        if q != p:
            X[q] = x[a <= 12]
        else:
            X["same"], X["new"] = x[a <= 12], x[a >= 13]
    I = imu.Imu(X, fresh.DSADS["fs"], [(g * imu.G0, np.deg2rad(1200)) for g in fresh.DSADS["acc_range_g"]])
    I.copy = True
    tr = [q for q in people if q != p]
    I.reference(tr)
    fd = I.field(tr)
    opt, nrel = recipe.V3["wearables"]
    fd.nrel = nrel
    batches = {nm: (I.batch(nm), np.full(I.runs(nm), p)) for nm in ("same", "new")}
    res, cut, nlim = score(fd, tr, opt, False, batches)
    return [dict(K="all", draw=0, nfit=len(tr), nlimit=nlim, cut=cut, res=res, rep=None)]


def job(a):
    data, what, part, k = a
    p = KEEP / f"{data}_{what}_{part}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0 = time.time()
    rows = job_act(k) if what == "act" else job_k(data, part, k)
    p.write_bytes(pickle.dumps(dict(data=data, what=what, part=part, fold=k, rows=rows)))
    rep = [r["rep"] for r in rows if r["rep"] is not None]
    return f"{p.name}: {len(rows)} fits, repeat of round 5 {rep}, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=SETS + LOCKED)
    ap.add_argument("what", nargs="?", default="k", choices=("k", "act"))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", default="", help="comma-separated job numbers in the order of jobs() (default: all)")
    ar = ap.parse_args()
    if ar.data in LOCKED:
        from caf.data import fresh
        if not (fresh.frozen(TAG) and fresh.frozen("freeze-3") and fresh.frozen("freeze-2")):
            raise SystemExit(f"no tag {TAG}: E4L is not written down and pushed, the locked sets stay closed")
    KEEP.mkdir(parents=True, exist_ok=True)
    J = jobs(ar.data, ar.what)
    if ar.folds.strip():
        sel = [int(x) for x in ar.folds.split(",") if x.strip()]
        if not set(sel) <= set(range(len(J))):
            raise SystemExit(f"{ar.data} {ar.what} has jobs 0 to {len(J) - 1}, not {sel}")
        J = [J[i] for i in sel]
    print(f"== e4 {ar.data} {ar.what}: {len(J)} jobs {time.strftime('%H:%M:%S')}", flush=True)
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
