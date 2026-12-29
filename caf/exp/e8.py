"""E8 (plan 10): do trust weights help the task? FRESH data, after the freeze. One small classifier per sensor, fused by the rules W1 to W9
(plan 8.2). Trust settings frozen in caf/recipe.py (TRUST, W_MIN), trust from the smallest of the left-out scores (T4; the ICU's split
version has one fit), limit at the dataset's promise. Faults start and end inside the run; one and two broken sensors.

    dsads, realdisp  activities, one classifier per IMU on its window features (as E0 on PAMAP2)
    vtac             true or false alarm, one classifier per channel (beat rate and the seven inside numbers, against the patient's calm stretch)
    plant            process fault (28) or normal running, one classifier per sensor on its hourly level, spread and inside checks; one model per
                     mode. Plan 10 allowed one model on repaired inputs here; per-sensor classifiers keep every field on the frozen weight
                     rules (use A of plan 5.6), with no new method code after the freeze.

VOUCH-3 (plan 10, E8, written down on 2026-12-27 before any E8 run): the trust comes from VOUCH-3 (recipe.V3, tag freeze-3) with its copy
numbers (wearables Imu.copy, plant "copy" in the field's kinds, ICU the case files of caf/exp/icu_copy.py: e1_cases_copy.pkl for the fit,
e8_cases_copy.pkl for the test alarms; development: e0_cases_copy.pkl). The classifiers' inputs do not change (Icu.flat and the plant's
features read no copy number; the plant's classifier batches are built without them).

E8R (plan 10, written down on 2026-12-27): the same on the locked round-2 sets with tasks of their own (Luo walking surface, the rig's valve
condition, VitalDB ventricular rhythm), into data/proc/e8r/; refused unless the tag e8r exists and caf/ is unchanged since it.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e8.py <dsads|realdisp|vtac|plant|luo|hydraulic|vitaldb> [--procs 2]     -> data/proc/e8/ (e8r/)
Table and test: caf/exp/e8_test.py. The ICU part needs faults on false alarms too: caf/exp/icu_cases.py --vtac --all (data/proc/vtac/e8_cases.pkl).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, core, recipe, weights  # noqa: E402
from caf.baselines.learned import Supervised  # noqa: E402
from caf.data import faults  # noqa: E402

KEEP = ROOT / "data" / "proc" / "e8"
SEEN = Supervised.KINDS                                                     # kinds W6 trains on
ALPHA = {"dsads": 0.125, "realdisp": 0.10, "vtac": 0.10, "plant": 0.10, "pamap2": 0.125, "cinc": 0.10,     # pamap2, cinc, plant mode 1: code tests only
         "luo": 0.10, "hydraulic": 0.10, "vitaldb": 0.10}                   # E8R
RULES = ("W1 equal", "W2 certainty", "W3 QMF", "W4 PDF", "W5 Sagha", "W6 trained with faults", "W7 removal", "W8 trust", "W8 trust, one fit",
         "W6+W8", "W9 known")


# ------------------------------------------------------------------------------------------------ shared
def standardiser(X):
    """Mean and SD (+1e-6) per sensor and feature over the training rows. A column with a missing value (ICU: a channel absent from an alarm)
    uses the mean and SD of the values it has; found in E8 (plan 10): the plain mean of such a column is NaN, which nan_to_num made 0 for every
    row, so the ICU classifiers saw only zeros. A column without a missing value is computed exactly as before."""
    import warnings
    nan = np.isnan(X).any(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # a column that is never observed stays NaN, then 0
        mu = np.where(nan, np.nanmean(X, 0), X.mean(0))
        sd = np.where(nan, np.nanstd(X, 0), X.std(0)) + 1e-6
    return mu, sd


class Heads:
    """The four classifier sets of E0 (plain, QMF, PDF, trained with broken inputs) on standardised per-sensor features, and Sagha on a
    validation set."""

    def __init__(self, X, y, K, bad, Xval, seed):
        self.mu, self.sd = standardiser(X)                                  # per sensor and feature
        n = np.bincount(y, minlength=K)
        w = (len(y) / K / np.maximum(n, 1))[y]
        self.net = {m: weights.train_heads(self.z(X), y, w, K, m, seed=seed, bad=self.z(bad) if m == "broken" else None) for m in ("plain", "qmf", "pdf", "broken")}
        self.sagha = weights.Sagha().fit(self.net["plain"](self.z(Xval)[None])[0][0])

    def z(self, x):
        return np.clip(np.nan_to_num((x - self.mu) / self.sd), -10, 10)


def judge(H, x, S_all, S_one, lim, broken, on, miss=None):
    """Fused class per rule (R, T) for features x (R, T, M, P); trust from VOUCH scores (R, T, M); broken (R, M) or None; miss (R, T, M)."""
    s = {m: f(H.z(x)) for m, f in H.net.items()}
    pl = s["plain"][0]
    bk = np.zeros(pl.shape[:-1], bool) if broken is None else on[..., None] & broken[:, None]
    r = core.trust(S_all, lim, **recipe.TRUST)
    r1 = core.trust(S_one, lim, **recipe.TRUST)
    W = {"W1 equal": (pl, weights.equal(pl)), "W2 certainty": (pl, weights.certainty(pl)), "W3 QMF": (s["qmf"][0], weights.energy(s["qmf"][0])),
         "W4 PDF": (s["pdf"][0], weights.pdf_weights(s["pdf"][1], s["pdf"][0])), "W5 Sagha": (pl, H.sagha(pl)), "W6 trained with faults": (s["broken"][0], weights.equal(pl)),
         "W7 removal": (pl, weights.removal(r)), "W8 trust": (pl, weights.from_trust(r, recipe.W_MIN)), "W8 trust, one fit": (pl, weights.from_trust(r1, recipe.W_MIN)),
         "W6+W8": (s["broken"][0], weights.from_trust(r, recipe.W_MIN)), "W9 known": (pl, weights.known(bk))}
    out = {}
    for c, (z, w) in W.items():
        if miss is not None:                                                # a missing sensor has no say under any rule
            w = np.where(miss, 0.0, w)
            w = np.where(w.sum(-1, keepdims=True) > 0, w, np.where(miss, 0.0, 1.0))
        out[c] = weights.fuse(z, w).astype(np.int16)
    return out, (1 - r).mean(1).max(1)                                      # trust lost by the worst sensor, per run


def item(preds, lab, on, after, nb, names, world, size):
    return dict(preds=preds, lab=lab.astype(np.int16), on=on, after=after, nb=np.asarray(nb), names=np.asarray(names), world=np.asarray(world), size=size)


# ------------------------------------------------------------------------------------------------ wearables
def wearables(data, k, reps=4):
    from e0_trust import broken_training, feats, labels, windows
    from caf.data import fresh
    from caf.fields import imu
    from caf.fields.imu import BLOCK
    I = imu.pamap2(ROOT / "data" / "proc" / "pamap2") if data == "pamap2" else imu.fresh(data)
    B = bench.ImuBench(I, reps=reps)
    tr, (p,) = B.worlds(k)
    val = tr[k % len(tr)]                                                   # Sagha's validation person; not used to train the classifiers
    I.reference(tr)
    if data == "pamap2":
        Y0 = {q: np.load(ROOT / "data" / "proc" / "pamap2" / f"subject{q}.npz")["y"] for q in B.people}
        K = 12
    elif data == "dsads":
        Y0 = {q: fresh.dsads(q)[1] - 1 for q in B.people}
        K = 19
    else:
        Y0 = {q: fresh.realdisp(f"subject{q}_ideal.log")[1] - 1 for q in B.people}           # 0 = no activity -> -1
        K = 33
    Y = {q: labels(Y0[q], I.L) for q in B.people}
    X = {q: np.stack([feats(windows(I.X[q][:, m], I.L), I.fs) for m in range(I.M)], 1) for q in B.people}
    fit = [q for q in tr if q != val]
    good = {q: np.flatnonzero(Y[q] >= 0) for q in B.people}
    A, y = np.concatenate([X[q][good[q]] for q in fit]), np.concatenate([Y[q][good[q]] for q in fit])
    bad = np.concatenate([broken_training(I, q, np.random.default_rng([31, k, q]))[good[q]] for q in fit])
    H = Heads(A, y, K, bad, X[val][good[val]], seed=k)
    I.copy = True                                                           # VOUCH-3: the copy numbers (plan 5.13)
    fd = B.field(tr)
    o, fd.nrel = recipe.V3["wearables"]
    v = core.Vouch(fd, tr, replace(o, wait=0))
    lim = core.trust_limit([f.score(fd.data[q]) for f, q in zip(v.fits, tr)], ALPHA[data], **recipe.TRUST)
    nr = I.runs(p)
    Yr, Xr = Y[p][: nr * BLOCK].reshape(nr, BLOCK), X[p][: nr * BLOCK].reshape(nr, BLOCK, I.M, -1)
    out = dict(lim=lim, items=[], K=K)
    t = np.arange(BLOCK)[None]
    cb, _ = B.clean(k)
    sc = v.scores(cb, ("one", "all"))
    pr, lost = judge(H, Xr, sc["all"], sc["one"], lim, None, None)
    out["lost"] = float(lost.mean())
    out["items"].append(item(pr, Yr, np.zeros((nr, BLOCK), bool), np.zeros((nr, BLOCK), bool), np.zeros(nr), np.full(nr, "none"), np.full(nr, p), "none"))
    for c in B.cases(k):
        x = Xr[c["run"]].copy()
        for i, (r, br) in enumerate(zip(c["run"], c["faults"])):
            a = r * BLOCK * I.L
            for m, fs_ in br.items():
                q = np.array(I.X[p][a:a + BLOCK * I.L, m], float)
                for cols, f in fs_:
                    q[f["a"] - a:f["b"] - a, cols] = faults.segment(I.X[p][:, m, cols], f, I.mu[m, cols], I.sd[m, cols])[: BLOCK * I.L - (f["a"] - a)]
                x[i, :, m] = feats(windows(q, I.L), I.fs)
        st = c["start"]
        on, after = (t >= st[:, None]) & (t < st[:, None] + 24), t >= st[:, None] + 26
        sc = v.scores(c["batch"], ("one", "all"))
        pr, _ = judge(H, x, sc["all"], sc["one"], lim, c["broken"], on)
        out["items"].append(item(pr, Yr[c["run"]], on, after, c["broken"].sum(1), c["names"], np.full(len(st), p), c["size"]))
    return out


# ------------------------------------------------------------------------------------------------ ICU (VTaC)
def cinc_as_vtac():
    """Development data (CinC 2015) in the form of the VTaC cases, for a code test only: a fixed random split of the records."""
    R = pickle.loads((ROOT / "data" / "proc" / "cinc2015" / "e0_cases_copy.pkl").read_bytes())
    sp = np.random.default_rng(5).choice(["train", "val", "test"], len(R), p=[.7, .15, .15])
    for r, s in zip(R, sp):
        r.update(split=str(s), event=r["record"], cases=[c for c in r["cases"] if c["when"] == "alarm"])
    return R


def vtac(k=0, dev=False):
    from caf.bench_fresh import VtacBench
    from caf.fields.icu import Icu
    R = cinc_as_vtac() if dev else pickle.loads((ROOT / "data" / "proc" / "vtac" / "e8_cases_copy.pkl").read_bytes())
    fit = [r for r in R if r["true"]] if dev else pickle.loads((ROOT / "data" / "proc" / "vtac" / "e1_cases_copy.pkl").read_bytes())
    Bv = VtacBench(R=fit)                                                   # the E1 bench with its copy numbers: fit and limit from training and validation records
    tr = Bv.tr
    fd = Bv.field(tr)
    if "copy" not in fd.kinds:
        raise SystemExit("VOUCH-3 needs the copy numbers of every training alarm")
    v = core.Vouch(fd, tr, recipe.V3["icu"][0], split=True)
    second = tr[len(tr) // 2:]
    lim = core.trust_limit([v.one.score(fd.data[w]) for w in second], ALPHA["vtac"], **recipe.TRUST)
    ev = lambda e, rel, ins, cp=None: Bv.event(e, rel, ins, cp)             # noqa: E731  cp: the copy numbers (VOUCH-3)
    clean = lambda e: ev(e, *e["clean"]["alarm"], e.get("copy", {}).get("alarm"))           # noqa: E731
    case = lambda e, c: ev(e, c["rel"], c["ins"], c.get("copy"))           # noqa: E731
    feat = lambda evs: Icu.flat(Icu.batch(evs))[:, 0].reshape(len(evs), 4, -1)          # noqa: E731  (N, 4 channels, 8)
    present = lambda e: np.isin(np.arange(4), e["have"])                    # noqa: E731
    by = {s: [e for e in R if e["split"] == s] for s in ("train", "val", "test")}
    Xtr = feat([clean(e) for e in by["train"]])
    ytr = np.array([int(e["true"]) for e in by["train"]])
    bad = Xtr.copy()                                                        # W6: a channel's features under a seen fault kind, where one exists
    for i, e in enumerate(by["train"]):
        for c in e["cases"]:
            if len(c["sensors"]) == 1 and c["size"] == "large" and c["names"][0] in SEEN:
                bad[i, c["sensors"][0]] = feat([case(e, c)])[0, c["sensors"][0]]
    H = Heads(Xtr, ytr, 2, bad, feat([clean(e) for e in by["val"]]), seed=0)
    out = dict(lim=lim, items=[], K=2)
    T = by["test"]
    rid = {r: i for i, r in enumerate(sorted({e["record"] for e in T}))}
    xc = feat([clean(e) for e in T])[:, None]
    miss = np.stack([~present(e) for e in T])[:, None]
    sc = v.scores(Icu.batch([clean(e) for e in T]), ("one",))["one"]
    lab = np.array([int(e["true"]) for e in T])[:, None]
    pr, lost = judge(H, xc, sc, sc, lim, None, None, miss)
    tru = lab[:, 0] == 1
    out["lost"], out["lost_false_alarms"] = float(lost[tru].mean()), float(lost[~tru].mean())      # the promise is about true-alarm records
    out["lost_run"], out["lost_true"] = np.asarray(lost, float), tru        # plan 5.14, step 0b-1: each alarm's trust lost and its record,
    out["lost_record"] = np.array([rid[e["record"]] for e in T])            # so the scorer can also average per record, as T4 does
    out["items"].append(item(pr, lab, np.zeros_like(lab, bool), np.zeros_like(lab, bool), np.zeros(len(T)), np.full(len(T), "none"), [rid[e["record"]] for e in T], "none"))
    for size in ("large", "small"):
        rows = [(e, c) for e in T for c in e["cases"] if c["size"] == size]
        if not rows:
            continue
        evs = [case(e, c) for e, c in rows]
        brk = np.zeros((len(rows), 4), bool)
        for i, (_, c) in enumerate(rows):
            brk[i, list(c["sensors"])] = True
        sc = v.scores(Icu.batch(evs), ("one",))["one"]
        on = np.ones((len(rows), 1), bool)
        pr, _ = judge(H, feat(evs)[:, None], sc, sc, lim, brk, on, np.stack([~present(e) for e, _ in rows])[:, None])
        out["items"].append(item(pr, np.array([int(e["true"]) for e, _ in rows])[:, None], on, np.zeros_like(on), brk.sum(1), ["+".join(c["names"]) for _, c in rows],
                                 [rid[e["record"]] for e, _ in rows], size))
    return out


# ------------------------------------------------------------------------------------------------ plant (multi-mode TEP)
def plant(mode, reps=2, seed=0):
    from caf.bench_fresh import J, MmTepBench
    Bm = MmTepBench(mode)
    F = len(Bm.faults)
    tr = [f for f in Bm.faults if f not in Bm.dropped]                      # the classifier knows every fault; the test runs are new. A fault with
    #                                                                         no window to learn from is no world (E1's rule, bench_fresh.no_window:
    #                                                                         mode 4, fault 7); found when mode 4 stopped on it in this run
    ref = Bm.pre[:, : Bm.TRAIN].reshape(-1, Bm.pre.shape[-1])
    mu, sd = ref.mean(0), ref.std(0)
    sd = np.where(sd > 1e-6, sd, 1.0)
    Z = np.concatenate([Bm.pre[:, : Bm.TRAIN].reshape(-1, *Bm.pre.shape[2:]), Bm.post.reshape(-1, *Bm.post.shape[2:])])
    Z = (Z - mu) / sd
    from caf.bench_fresh import MmPlant, EDGE, H as HH
    n0 = F * Bm.TRAIN
    world = np.r_[np.zeros(n0, int), np.repeat(Bm.faults, Bm.R)]
    run = np.r_[np.tile(np.arange(Bm.TRAIN), F), np.tile(np.arange(Bm.R), F)]
    live = np.r_[np.full(n0, 24), Bm.live.reshape(-1)]
    P = MmPlant(Z, world, np.arange(1, 24)[None] < live[:, None], HH, J, world == 0, edge=EDGE, live=live)
    o, _ = recipe.V3["plant"]
    fd = P.field(tr, runs=run < Bm.TRAIN, kinds=o.kinds)                   # VOUCH-3: "copy" among the kinds, so every batch carries it
    v = core.Vouch(fd, tr, replace(o, wait=0))
    lim = core.trust_limit([f.score(fd.data[q]) for f, q in zip(v.fits, tr)], ALPHA["plant"], **recipe.TRUST)
    V = P.V

    def feat(b):
        """(N, T, J, 7): this hour's and the last hour's level and spread of each sensor, and its inside checks."""
        A = b["A"]
        x = [A[0][..., :J], A[0][..., V:V + J], A[1][..., :J], A[1][..., V:V + J]]
        return np.concatenate([np.stack(x, -1), b["own"]["floor"], b["own"]["shape"]], -1)

    def lab(i):
        return np.repeat(np.where(world[i] == 0, 0, world[i])[:, None], 23, 1)        # class 0 = normal running, else the fault

    trn = np.flatnonzero(run < Bm.TRAIN)
    P.copy = False                                                          # the classifiers read no copy number: their batches go without
    bt = P.batch(trn)
    ok = bt["ok"]
    Xtr, ytr = feat(bt)[ok], lab(trn)[ok]
    g = np.random.default_rng([seed, 41, mode])
    Zb = P.Z[trn].copy()
    for r in range(len(trn)):
        for j in range(J):
            y, f = faults.held(P.Z[trn[r], :, j], *P.hold[j], str(g.choice(SEEN)), g, "large", 2 * HH, Zb.shape[1], HH, 8 * HH, 4 * HH)
            if f is not None:
                Zb[r, :, j] = y
    bad = feat(P.batch(trn, {j: Zb[:, :, j] for j in range(J)}))[ok]
    val = np.flatnonzero((run == Bm.TRAIN - 1) & (world > 0))               # Sagha: the last training run of every fault
    H = Heads(Xtr, ytr, F + 1, bad, feat(P.batch(val))[P.ok[val]], seed=seed)
    P.copy = True
    te = np.flatnonzero((run >= Bm.TRAIN) & (world > 0))
    out = dict(lim=lim, items=[], K=F + 1)
    bc = P.batch(te)
    sc = v.scores(bc, ("one", "all"))
    T = np.arange(23)[None]
    okt = P.ok[te]
    pr, lost = judge(H, feat(bc), sc["all"], sc["one"], lim, None, None)
    out["lost"] = float(lost.mean())
    out["items"].append(item(pr, np.where(okt, lab(te), -1), np.zeros_like(okt), np.zeros_like(okt), np.zeros(len(te)), np.full(len(te), "none"), world[te], "none"))
    h = np.array([4, 8, 12])[run[te] % 3]                                   # fault from hour h for 8 hours, then gone
    keep = P.live[te] >= h + 8 + 4
    for size, m in [("large", 1)] * reps + [("small", 1), ("large", 2)]:
        for j in range(J):
            i = te[keep]
            js = np.stack([np.full(len(i), j)] + ([g.choice([x for x in range(J) if x != j], len(i))] if m == 2 else []), 1)
            Zc, names, good = P.Z[i].copy(), [], np.ones(len(i), bool)
            for r in range(len(i)):
                nm = []
                for x in js[r]:
                    y, f = faults.held(P.Z[i[r], :, x], *P.hold[x], str(g.choice(faults.GENERAL)), g, size, h[keep][r] * HH, (h[keep][r] + 8) * HH, HH, 8 * HH, 4 * HH)
                    nm.append("none" if f is None else f["name"])
                    if f is None:
                        good[r] = False
                    else:
                        Zc[r, :, x] = y
                names.append("+".join(nm))
            q = np.flatnonzero(good)
            brk = np.zeros((len(i), J), bool)
            np.put_along_axis(brk, js, True, 1)
            b = P.batch(i[q], {x: Zc[q][:, :, x] for x in np.unique(js)})
            st = h[keep][q] - 1
            on, after = (T >= st[:, None]) & (T < st[:, None] + 8) & P.ok[i[q]], (T >= st[:, None] + 10) & P.ok[i[q]]
            sc = v.scores(b, ("one", "all"))
            pr, _ = judge(H, feat(b), sc["all"], sc["one"], lim, brk[q], on)
            out["items"].append(item(pr, np.where(P.ok[i[q]], lab(i[q]), -1), on, after, brk[q].sum(1), [names[x] for x in q], world[i[q]], size))
    return out

# ------------------------------------------------------------------------------------------------ E8R (plan 10): the locked round-2 sets
LOCKED, TAG = ("luo", "hydraulic", "vitaldb"), "e8r-2"                     # e8r-2 = e8r with the fix of standardiser() (plan 10, E8R)
KEEP_R = ROOT / "data" / "proc" / "e8r"
SURFACES = ("flat even", "cobblestone", "upstairs", "downstairs", "slope up", "slope down", "bank left", "bank right", "grass")
VALVE = (100, 90, 80, 73)                                                   # valve condition in %, profile.txt (UCI 447)
VENTRICULAR = ("VT", "Patterned Ventricular Ectopy")                         # VitalDB rhythm strings (caf/data/vitaldb.py)


def surface(t):
    """Luo et al. 2020, Table 3: trial number -> walking surface (index into SURFACES); -1 for the calibration trials 1 to 3."""
    t = int(t)
    if t <= 3:
        return -1
    if t <= 9:
        return 0
    if t <= 15:
        return 1
    if t <= 27:
        return 2 if t % 2 == 0 else 3                                       # even upstairs, odd downstairs
    if t <= 39:
        return 4 if t % 2 == 0 else 5                                       # even slope up, odd slope down
    if t <= 51:
        return 6 if t % 2 == 0 else 7                                       # even bank left, odd bank right
    return 8


def untouched():
    """E8R: the tag e8r exists and caf/ is unchanged since it (tracked files)."""
    import subprocess
    from caf.data import fresh
    if not fresh.frozen(TAG):
        return False
    return subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", TAG, "--", "caf"], capture_output=True).returncode == 0


def wearables_folds(I, B, Y0, K, k, alpha):
    """E8 on wearables for a bench with several test people per fold (E8R on Luo; caf.bench_fresh.fold_imu_bench): wearables() with the test
    people's runs stacked in the bench's order. With one person per fold it gives wearables()' numbers (caf/checks/e8r_equiv.py)."""
    from e0_trust import broken_training, feats, labels, windows
    from caf.fields.imu import BLOCK
    tr, test = B.worlds(k)
    val = tr[k % len(tr)]                                                   # Sagha's validation person; not used to train the classifiers
    I.reference(tr)
    Y = {q: labels(Y0[q], I.L) for q in B.people}
    X = {q: np.stack([feats(windows(I.X[q][:, m], I.L), I.fs) for m in range(I.M)], 1) for q in B.people}
    fit = [q for q in tr if q != val]
    good = {q: np.flatnonzero(Y[q] >= 0) for q in B.people}
    A, y = np.concatenate([X[q][good[q]] for q in fit]), np.concatenate([Y[q][good[q]] for q in fit])
    bad = np.concatenate([broken_training(I, q, np.random.default_rng([31, k, q]))[good[q]] for q in fit])
    H = Heads(A, y, K, bad, X[val][good[val]], seed=k)
    I.copy = True                                                           # VOUCH-3: the copy numbers (plan 5.13)
    fd = B.field(tr)
    o, fd.nrel = recipe.V3["wearables"]
    v = core.Vouch(fd, tr, replace(o, wait=0))
    lim = core.trust_limit([f.score(fd.data[q]) for f, q in zip(v.fits, tr)], alpha, **recipe.TRUST)
    owner = np.concatenate([np.full(I.runs(p), p) for p in test])
    local = np.concatenate([np.arange(I.runs(p)) for p in test])
    Yr = np.concatenate([Y[p][: I.runs(p) * BLOCK].reshape(I.runs(p), BLOCK) for p in test])
    Xr = np.concatenate([X[p][: I.runs(p) * BLOCK].reshape(I.runs(p), BLOCK, I.M, -1) for p in test])
    nr = len(owner)
    out = dict(lim=lim, items=[], K=K)
    t = np.arange(BLOCK)[None]
    cb, _ = B.clean(k)
    sc = v.scores(cb, ("one", "all"))
    pr, lost = judge(H, Xr, sc["all"], sc["one"], lim, None, None)
    out["lost"] = float(lost.mean())
    out["items"].append(item(pr, Yr, np.zeros((nr, BLOCK), bool), np.zeros((nr, BLOCK), bool), np.zeros(nr), np.full(nr, "none"), owner, "none"))
    for c in B.cases(k):
        x = Xr[c["run"]].copy()
        for i, (r, br) in enumerate(zip(c["run"], c["faults"])):
            p, a = owner[r], local[r] * BLOCK * I.L                         # faults are in samples of the person's whole recording
            for m, fs_ in br.items():
                q = np.array(I.X[p][a:a + BLOCK * I.L, m], float)
                for cols, f in fs_:
                    q[f["a"] - a:f["b"] - a, cols] = faults.segment(I.X[p][:, m, cols], f, I.mu[m, cols], I.sd[m, cols])[: BLOCK * I.L - (f["a"] - a)]
                x[i, :, m] = feats(windows(q, I.L), I.fs)
        st = c["start"]
        on, after = (t >= st[:, None]) & (t < st[:, None] + 24), t >= st[:, None] + 26
        sc = v.scores(c["batch"], ("one", "all"))
        pr, _ = judge(H, x, sc["all"], sc["one"], lim, c["broken"], on)
        out["items"].append(item(pr, Yr[c["run"]], on, after, c["broken"].sum(1), c["names"], owner[c["run"]], c["size"]))
    return out


_LUO = {}


def luo(k, reps=4):
    """E8R wearables: Luo 2020, walking surface (Table 3), E1R's 10 folds of 3 people; the people as imu.fresh("luo") builds them."""
    from caf.bench_fresh import fold_imu_bench
    from caf.data import luo as L
    from caf.fields import imu
    if not _LUO:
        X, Y0 = {}, {}
        for p in L.LUO["people"]:
            x, info = L.person(p)
            y = np.full(len(x), -1, int)
            st = list(info["trial_starts"]) + [len(x)]
            for tn, a, b in zip(info["trials"], st[:-1], st[1:]):
                y[a:b] = surface(tn)
            X[p], Y0[p] = x, y
        _LUO.update(X=X, Y0=Y0)
    I = imu.Imu(_LUO["X"], L.LUO["fs"], (L.LUO["acc_range"], L.LUO["gyro_range"]))
    B = fold_imu_bench(I, 10, reps=reps)
    return wearables_folds(I, B, _LUO["Y0"], len(SURFACES), k, ALPHA["luo"])


def valve_labels(B, i, T1):
    """(len(i), T1) valve class of every window of runs i of the rig's bench (window t covers cycle t + 1 of the run); -1 past the run."""
    cyc = B.first[i][:, None] + 1 + np.arange(T1)[None]
    inside = np.arange(T1)[None] < (B.live[i] - 1)[:, None]
    v = B.cond[np.minimum(cyc, len(B.cond) - 1), 1]
    out = np.full(v.shape, -1, np.int16)
    for c, x in enumerate(VALVE):
        out[(v == x) & inside] = c
    if ((out < 0) & inside).any():
        raise ValueError("a valve condition outside VALVE")
    return out


def hydraulic(k, reps=2, seed=0):
    """E8R plant: the hydraulic rig, valve condition per cycle, E1R's 6 folds; as plant() on the rig's fold plant (caf/bench_hyd.py)."""
    from caf.bench_hyd import H as HH, HydBench, J
    o, _ = recipe.V3["plant"]
    B = HydBench(kinds=o.kinds)                                             # VOUCH-3: "copy" among the kinds
    tr, test = B.worlds(k)
    fd = B.field(tr)
    P = B._fold(k)
    v = core.Vouch(fd, tr, replace(o, wait=0))
    lim = core.trust_limit([f.score(fd.data[q]) for f, q in zip(v.fits, tr)], ALPHA["hydraulic"], **recipe.TRUST)
    V, T1 = P.V, P.ok.shape[1]

    def feat(b):
        A = b["A"]
        x = [A[0][..., :J], A[0][..., V:V + J], A[1][..., :J], A[1][..., V:V + J]]
        return np.concatenate([np.stack(x, -1), b["own"]["floor"], b["own"]["shape"]], -1)

    trn = np.flatnonzero(np.isin(P.world, tr))
    P.copy = False                                                          # the classifiers read no copy number
    bt = P.batch(trn)
    ok = bt["ok"]
    Xtr, ytr = feat(bt)[ok], valve_labels(B, trn, T1)[ok]
    g = np.random.default_rng([seed, 43, k])
    Zb = P.Z[trn].copy()
    for r in range(len(trn)):
        for j in range(J):
            y, f = faults.held(P.Z[trn[r], :, j], *P.hold[j], str(g.choice(SEEN)), g, "large", 2 * HH, Zb.shape[1], HH, 8 * HH, 4 * HH)
            if f is not None:
                Zb[r, :, j] = y
    bad = feat(P.batch(trn, {j: Zb[:, :, j] for j in range(J)}))[ok]
    val = np.array([max(np.flatnonzero(P.world == w), key=lambda r: B.first[r]) for w in tr])    # Sagha: the last run of every training world
    H = Heads(Xtr, ytr, len(VALVE), bad, feat(P.batch(val))[P.ok[val]], seed=seed)
    P.copy = True
    te = np.flatnonzero(np.isin(P.world, test))
    out = dict(lim=lim, items=[], K=len(VALVE))
    bc = P.batch(te)
    sc = v.scores(bc, ("one", "all"))
    T = np.arange(T1)[None]
    okt = P.ok[te]
    pr, lost = judge(H, feat(bc), sc["all"], sc["one"], lim, None, None)
    out["lost"] = float(lost.mean())
    out["items"].append(item(pr, np.where(okt, valve_labels(B, te, T1), -1), np.zeros_like(okt), np.zeros_like(okt), np.zeros(len(te)), np.full(len(te), "none"),
                             P.world[te], "none"))
    h = np.array([4, 8, 12])[np.arange(len(te)) % 3]                        # fault from cycle h for 8 cycles, then gone, in turn over the runs
    keep = P.live[te] >= h + 8 + 4
    for size, m in [("large", 1)] * reps + [("small", 1), ("large", 2)]:
        for j in range(J):
            i = te[keep]
            js = np.stack([np.full(len(i), j)] + ([g.choice([x for x in range(J) if x != j], len(i))] if m == 2 else []), 1)
            Zc, names, good = P.Z[i].copy(), [], np.ones(len(i), bool)
            for r in range(len(i)):
                nm = []
                for x in js[r]:
                    y, f = faults.held(P.Z[i[r], :, x], *P.hold[x], str(g.choice(faults.GENERAL)), g, size, h[keep][r] * HH, (h[keep][r] + 8) * HH, HH, 8 * HH, 4 * HH)
                    nm.append("none" if f is None else f["name"])
                    if f is None:
                        good[r] = False
                    else:
                        Zc[r, :, x] = y
                names.append("+".join(nm))
            q = np.flatnonzero(good)
            brk = np.zeros((len(i), J), bool)
            np.put_along_axis(brk, js, True, 1)
            b = P.batch(i[q], {x: Zc[q][:, :, x] for x in np.unique(js)})
            st = h[keep][q] - 1
            on, after = (T >= st[:, None]) & (T < st[:, None] + 8) & P.ok[i[q]], (T >= st[:, None] + 10) & P.ok[i[q]]
            sc = v.scores(b, ("one", "all"))
            pr, _ = judge(H, feat(b), sc["all"], sc["one"], lim, brk[q], on)
            out["items"].append(item(pr, np.where(P.ok[i[q]], valve_labels(B, i[q], T1), -1), on, after, brk[q].sum(1), [names[x] for x in q], P.world[i[q]], size))
    return out


def icu_task(fit, R, label, alpha, lost_on=None):
    """E8 in the ICU for any task: vtac() with the bench's records `fit` (VOUCH's fit and limit), the task's records R (split train / val /
    test) and their label(e) in {0, 1}; trust lost measured on the records lost_on(e) (None: all). With fit, R, the alarm truth and
    lost_on = true alarms it gives vtac(dev=True)'s numbers (caf/checks/e8r_equiv.py)."""
    from caf.bench_fresh import VtacBench
    from caf.fields.icu import Icu
    Bv = VtacBench(R=fit)
    tr = Bv.tr
    fd = Bv.field(tr)
    if "copy" not in fd.kinds:
        raise SystemExit("VOUCH-3 needs the copy numbers of every training record")
    v = core.Vouch(fd, tr, recipe.V3["icu"][0], split=True)
    second = tr[len(tr) // 2:]
    lim = core.trust_limit([v.one.score(fd.data[w]) for w in second], alpha, **recipe.TRUST)
    ev = lambda e, rel, ins, cp=None: Bv.event(e, rel, ins, cp)             # noqa: E731
    clean = lambda e: ev(e, *e["clean"]["alarm"], e.get("copy", {}).get("alarm"))           # noqa: E731
    case = lambda e, c: ev(e, c["rel"], c["ins"], c.get("copy"))           # noqa: E731
    feat = lambda evs: Icu.flat(Icu.batch(evs))[:, 0].reshape(len(evs), 4, -1)          # noqa: E731
    present = lambda e: np.isin(np.arange(4), e["have"])                    # noqa: E731
    by = {s: [e for e in R if e["split"] == s] for s in ("train", "val", "test")}
    Xtr = feat([clean(e) for e in by["train"]])
    ytr = np.array([label(e) for e in by["train"]])
    bad = Xtr.copy()
    for i, e in enumerate(by["train"]):
        for c in e["cases"]:
            if len(c["sensors"]) == 1 and c["size"] == "large" and c["names"][0] in SEEN:
                bad[i, c["sensors"][0]] = feat([case(e, c)])[0, c["sensors"][0]]
    H = Heads(Xtr, ytr, 2, bad, feat([clean(e) for e in by["val"]]), seed=0)
    out = dict(lim=lim, items=[], K=2)
    T = by["test"]
    rid = {r: i for i, r in enumerate(sorted({e["record"] for e in T}))}
    xc = feat([clean(e) for e in T])[:, None]
    miss = np.stack([~present(e) for e in T])[:, None]
    sc = v.scores(Icu.batch([clean(e) for e in T]), ("one",))["one"]
    lab = np.array([label(e) for e in T])[:, None]
    pr, lost = judge(H, xc, sc, sc, lim, None, None, miss)
    on_ = np.array([True if lost_on is None else bool(lost_on(e)) for e in T])
    out["lost"] = float(lost[on_].mean())
    if (~on_).any():
        out["lost_false_alarms"] = float(lost[~on_].mean())
    out["items"].append(item(pr, lab, np.zeros_like(lab, bool), np.zeros_like(lab, bool), np.zeros(len(T)), np.full(len(T), "none"), [rid[e["record"]] for e in T], "none"))
    for size in ("large", "small"):
        rows = [(e, c) for e in T for c in e["cases"] if c["size"] == size]
        if not rows:
            continue
        evs = [case(e, c) for e, c in rows]
        brk = np.zeros((len(rows), 4), bool)
        for i, (_, c) in enumerate(rows):
            brk[i, list(c["sensors"])] = True
        sc = v.scores(Icu.batch(evs), ("one",))["one"]
        on = np.ones((len(rows), 1), bool)
        pr, _ = judge(H, feat(evs)[:, None], sc, sc, lim, brk, on, np.stack([~present(e) for e, _ in rows])[:, None])
        out["items"].append(item(pr, np.array([label(e) for e, _ in rows])[:, None], on, np.zeros_like(on), brk.sum(1), ["+".join(c["names"]) for _, c in rows],
                                 [rid[e["record"]] for e, _ in rows], size))
    return out


def vitaldb_task():
    """E8R ICU: VitalDB, ventricular rhythm at the event (VT or patterned ventricular ectopy) against every other rhythm; E1R's cases with
    their copy numbers (E1R-2's case file), the one event that could not be fetched left out (as E1R)."""
    from caf.data import vitaldb
    R = [r for r in pickle.loads((ROOT / "data" / "proc" / "vitaldb" / "e1r_cases_copy.pkl").read_bytes()) if r["have"]]
    rhythm = {(e["record"], e["event"]): e["rhythm"] for e in vitaldb.read_events()}
    return icu_task(R, R, lambda e: int(rhythm[e["record"], e["event"]] in VENTRICULAR), ALPHA["vitaldb"])


def job(a):
    data, part = a
    dev = data in ("pamap2", "cinc") or (data == "plant" and part == 1)
    locked = data in LOCKED
    p = (KEEP_R if locked else KEEP / "dev" if dev else KEEP) / f"{data}_{part}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        return f"{p.name} exists"
    if locked and not untouched():
        raise SystemExit(f"{data}: no tag {TAG}, or caf/ differs from it; the locked sets are not read")
    t0 = time.time()
    if locked:
        r = luo(part) if data == "luo" else hydraulic(part) if data == "hydraulic" else vitaldb_task()
    else:
        r = wearables(data, part) if data in ("dsads", "realdisp", "pamap2") else vtac() if data == "vtac" else vtac(dev=True) if data == "cinc" else plant(part)
    p.write_bytes(pickle.dumps(r))
    return f"{p.name}: {sum(len(x['nb']) for x in r['items'])} runs, trust limit {r['lim']:.3g}, trust lost when healthy {r['lost']:.3f}, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(ALPHA))
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--folds", type=int, nargs="*", default=[])
    ar = ap.parse_args()
    from caf.data import fresh
    if not (fresh.frozen() and fresh.frozen("freeze-3")):
        raise SystemExit("no tag freeze-1 or freeze-3")
    if ar.data in LOCKED and not untouched():
        raise SystemExit(f"no tag {TAG}, or caf/ differs from it: the locked sets are not read")
    KEEP.mkdir(parents=True, exist_ok=True)
    parts = {"dsads": ar.folds or range(8), "realdisp": ar.folds or range(17), "vtac": [0], "plant": ar.folds or [2, 3, 4, 5, 6], "pamap2": ar.folds or range(8), "cinc": [0],
             "luo": ar.folds or range(10), "hydraulic": ar.folds or range(6), "vitaldb": [0]}[ar.data]
    J = [(ar.data, k) for k in parts]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
