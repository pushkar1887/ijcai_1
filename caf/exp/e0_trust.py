"""E0, trust step and weighting baselines W1 to W9 on PAMAP2 (DEVELOPMENT data). Chooses kappa, the return speed and w_min; not a paper result.

One small classifier per IMU on that IMU's own window features, held-out person, faults of the published menu that start and END inside a
two-minute run. Accuracy per labelled window in three phases: while the sensor is broken, after it has recovered, and without any fault.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e0_trust.py [--folds 0 1 ...] [--reps 4]     -> data/proc/e0/trust_*.pkl
                    .venv\\Scripts\\python -I caf\\exp\\e0_trust.py table                              -> caf/results/e0/trust.txt
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import argparse
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, core, recipe, weights  # noqa: E402
from caf.baselines.learned import Supervised  # noqa: E402
from caf.data import faults  # noqa: E402
from caf.fields.imu import BLOCK, pamap2  # noqa: E402

KEEP, OUT, K = ROOT / "data" / "proc" / "e0", ROOT / "caf" / "results" / "e0" / "trust.txt", 12
SEEN = Supervised.KINDS                                                     # fault kinds that W6 trains on; the others are new to it
GRID = [(w, k, up) for w in (0, 2) for k in (0.5, 1.0, 2.0) for up in (0.05, 0.2)]
WMIN, ALPHA = (0.0, 0.1, 0.25, 0.5), (0.125, 0.20)


def feats(x, fs):
    """x (n, L, 6) -> (n, 26): mean and log spread per axis, log energy of acceleration and rotation in five bands, log jerk and roughness."""
    x = np.nan_to_num(np.asarray(x, float))
    p = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)) ** 2 / x.shape[1]
    f = np.fft.rfftfreq(x.shape[1], 1 / fs)
    e = [p[:, (f >= a) & (f < b)].sum(1) for a, b in ((.2, 1), (1, 2), (2, 4), (4, 8), (8, 20))]
    g = lambda v: np.stack([v[:, :3].sum(1), v[:, 3:].sum(1)], 1)           # noqa: E731
    d = np.diff(x, axis=1)
    return np.concatenate([x.mean(1), np.log(x.std(1) + .02)] + [np.log(g(v) + 1e-3) for v in e] + [np.log(g(d.std(1)) + 1e-3), np.log(g(np.diff(d, axis=1).std(1)) + 1e-3)], 1)


def windows(x, L):
    n = len(x) // L
    return x[: n * L].reshape(n, L, *x.shape[1:])


def labels(y, L):
    w = windows(y, L)
    return np.where((w == w[:, :1]).all(1), w[:, 0], -1)


def broken_training(I, p, g):
    """Every sensor of person p broken all the time, a new fault of the seen kinds every 60 s. (n, M, P)"""
    X, dur, out = I.X[p], int(60 * I.fs), []
    for m in range(I.M):
        x = np.array(X[:, m], float)
        for a in range(0, len(x) - dur, dur):
            f = faults.draw(str(g.choice(SEEN)), g, "large", a, a + dur, len(x), I.fs, win=I.L, ramp=dur, min_lag=dur)
            if f is not None:
                c = [slice(0, 3), slice(3, 6), slice(0, 6)][int(g.integers(3))]
                x[a:a + dur, c] = faults.segment(X[:, m, c], f, I.mu[m, c], I.sd[m, c])
        out.append(feats(windows(x, I.L), I.fs))
    return np.stack(out, 1)


def fold(k, reps):
    t0 = time.time()
    I = pamap2(ROOT / "data" / "proc" / "pamap2")
    B = bench.ImuBench(I, reps=reps)
    tr, (p,) = B.worlds(k)
    val = tr[k % len(tr)]                                                   # sets the limits of W5; not used to train the classifiers
    Y = {q: labels(np.load(ROOT / "data" / "proc" / "pamap2" / f"subject{q}.npz")["y"], I.L) for q in B.people}
    X = {q: np.stack([feats(windows(I.X[q][:, m], I.L), I.fs) for m in range(I.M)], 1) for q in B.people}
    I.reference(tr)                                                         # fault sizes from the training people only
    fit = [q for q in tr if q != val]
    good = {q: np.flatnonzero(Y[q] >= 0) for q in B.people}
    A = np.concatenate([X[q][good[q]] for q in fit])
    mu, sd = A.mean(0), A.std(0) + 1e-6
    z = lambda x: np.clip((x - mu) / sd, -10, 10)                           # noqa: E731
    y = np.concatenate([Y[q][good[q]] for q in fit])
    n = np.bincount(y, minlength=K)
    w = (len(y) / K / np.maximum(n, 1))[y]
    bad = z(np.concatenate([broken_training(I, q, np.random.default_rng([31, k, q]))[good[q]] for q in fit]))
    net = {m: weights.train_heads(z(A), y, w, K, m, seed=k, bad=bad if m == "broken" else None) for m in ("plain", "qmf", "pdf", "broken")}
    sagha = weights.Sagha().fit(net["plain"](z(X[val][good[val]])[None])[0])
    # VOUCH scores, trust limits from the left-out people
    fd, V, lim = B.field(tr), {}, {}
    for wait in (0, 2):
        V[wait] = v = core.Vouch(fd, tr, replace(recipe.WEARABLES, wait=wait))
        left = [f.score(fd.data[q]) for f, q in zip(v.fits, tr)]
        for kp in (0.5, 1.0, 2.0):
            for up in (0.05, 0.2):
                for a in ALPHA:
                    lim[(wait, kp, up), a] = core.trust_limit(left, a, kappa=kp, up=up)
    nr = I.runs(p)
    Yr, Xr = Y[p][: nr * BLOCK].reshape(nr, BLOCK), X[p][: nr * BLOCK].reshape(nr, BLOCK, I.M, -1)
    out = dict(person=p, lim=lim, rows=[], lost={})

    def judge(x, batch, run, broken, start, names, size):
        lab = Yr[run]
        t = np.arange(BLOCK)[None]
        on = np.zeros((len(run), BLOCK), bool) if start is None else (t >= start[:, None]) & (t < start[:, None] + 24)
        after = np.zeros_like(on) if start is None else t >= start[:, None] + 26                          # two windows for the 8-window mean to turn
        s = {m: f(z(x)) for m, f in net.items()}
        pl = s["plain"][0]
        bk = np.zeros(pl.shape[:-1], bool) if broken is None else on[..., None] & broken[:, None]
        W = {"W1 equal": (pl, weights.equal(pl)), "W2 certainty": (pl, weights.certainty(pl)), "W3 QMF": (s["qmf"][0], weights.energy(s["qmf"][0])),
             "W4 PDF": (s["pdf"][0], weights.pdf_weights(s["pdf"][1], s["pdf"][0])), "W5 Sagha": (pl, sagha(pl)),
             "W6 trained with faults": (s["broken"][0], weights.equal(pl)), "W9 known": (pl, weights.known(bk))}
        S = {}
        for wt, v in V.items():                                             # T4 holds for the smallest score of the left-out fits ("all")
            S[wt, "all"], S[wt, "one"] = (lambda d: (d["all"], d["one"]))(v.scores(batch, ("one", "all")))
        chosen = (0, recipe.TRUST["kappa"], recipe.TRUST["up"])
        for q in GRID:
            for a in ALPHA:
                r = core.trust(S[q[0], "all"], lim[q, a], kappa=q[1], up=q[2])
                if q == chosen:                                             # the same setting with one fit on all people: no proof covers it
                    r1 = core.trust(S[q[0], "one"], lim[q, a], kappa=q[1], up=q[2])
                    W["W8 trust, one fit", q, a, recipe.W_MIN] = (pl, weights.from_trust(r1, recipe.W_MIN))
                    W["W6+W8", q, a, recipe.W_MIN] = (s["broken"][0], weights.from_trust(r, recipe.W_MIN))
                if broken is None:
                    out["lost"][q, a] = float((1 - r).mean(1).max(1).mean())
                W["W7 removal", q, a] = (pl, weights.removal(r))
                for m in WMIN:
                    W["W8 trust", q, a, m] = (pl, weights.from_trust(r, m))
        ok = lab >= 0
        hit = {c: (weights.fuse(v, u) == lab) & ok for c, (v, u) in W.items()}
        for c, h in hit.items():
            for ph, sel in (("clean", np.ones_like(on)),) if start is None else (("broken", on), ("after", after)):
                d = (sel & ok).sum(1)
                out["rows"].append((c, ph, size, 0 if broken is None else broken.sum(1), names, (h & sel).sum(1), d))

    cb, _ = B.clean(k)
    judge(Xr, cb, np.arange(nr), None, None, None, "none")
    for c in B.cases(k):
        x = Xr[c["run"]].copy()
        for i, (r, br) in enumerate(zip(c["run"], c["faults"])):
            a = r * BLOCK * I.L
            for m, fs_ in br.items():
                q = np.array(I.X[p][a:a + BLOCK * I.L, m], float)
                for cols, f in fs_:
                    e = faults.segment(I.X[p][:, m, cols], f, I.mu[m, cols], I.sd[m, cols])
                    q[f["a"] - a:f["b"] - a, cols] = e[: BLOCK * I.L - (f["a"] - a)]
                x[i, :, m] = feats(windows(q, I.L), I.fs)
        judge(x, c["batch"], c["run"], c["broken"], c["start"], np.array(c["names"]), c["size"])
    KEEP.mkdir(parents=True, exist_ok=True)
    (KEEP / f"trust_{k}.pkl").write_bytes(pickle.dumps(out))
    print(f"fold {k} person {p}: {time.time() - t0:.0f} s", flush=True)


def table():
    R = [pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob("trust_[0-9].pkl"))]

    def acc(r, c, ph, n=None, fam=None):
        h = d = 0
        for (c_, p_, size, nb, names, a, b) in r["rows"]:
            if c_ != c or p_ != ph or size == "small":
                continue
            s = np.ones(len(a), bool)
            if n is not None:
                s &= nb == n
            if fam is not None:
                s &= np.array([x.split("+")[0] in fam for x in names])
            h, d = h + a[s].sum(), d + b[s].sum()
        return h / max(d, 1)
    keys = list(dict.fromkeys(x[0] for x in R[0]["rows"]))
    new = tuple(f for f in faults.IMU if f not in SEEN)
    col = [("no fault", dict(ph="clean")), ("one broken", dict(ph="broken", n=1)), ("two broken", dict(ph="broken", n=2)), ("after, one", dict(ph="after", n=1)),
           ("after, two", dict(ph="after", n=2)), ("one, new kinds", dict(ph="broken", n=1, fam=new))]
    T = {c: np.array([[acc(r, c, **kw) for _, kw in col] for r in R]) for c in keys}
    L = [f"E0 trust and weights, PAMAP2 development data, {len(R)} held-out people. Accuracy per window; after = from two windows after the end of the fault.",
         "Cells: mean over people, and difference to equal weights in points [95% over people].", f"{'rule':52s}" + "".join(f"{n:>30s}" for n, _ in col)]
    simple = [c for c in keys if isinstance(c, str)]
    score = {c: (T[c] - T["W1 equal"])[:, [1, 2]].mean() for c in keys if not isinstance(c, str)}
    best = sorted(score, key=lambda c: -score[c])
    pick = simple + [c for c in best if c[0] == "W8 trust"][:6] + [c for c in best if c[0] == "W7 removal"][:3]
    best_q = (0, recipe.TRUST["kappa"], recipe.TRUST["up"])
    first = [(n, best_q, x, recipe.W_MIN) for n in ("W8 trust", "W8 trust, one fit", "W6+W8") for x in ALPHA]
    pick = simple + first + [c for c in pick[len(simple):] if c not in first]                    # the chosen setting first, at both promises
    for c in pick:
        cells = []
        for j in range(len(col)):
            m, lo, hi = bench.ci(100 * (T[c] - T["W1 equal"])[:, j])
            cells.append(f"{T[c][:, j].mean():.3f} {m:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        L.append(f"{c if isinstance(c, str) else ' '.join(map(str, c)):52s}" + "".join(f"{x:>30s}" for x in cells))
    L.append("settings of W7/W8: (extra windows the score must hold, kappa, return speed), promise alpha, w_min. Trust from the smallest score of the left-out")
    L.append("fits (T4); 'one fit' = the same from one fit on all training people, which no proof covers.")
    L.append("trust lost by healthy people, mean over unseen people (promise alpha):")
    for q in GRID:
        L.append(f"   {str(q):18s} " + "  ".join(f"{a}: {np.mean([r['lost'][q, a] for r in R]):.3f} (limit {np.mean([r['lim'][q, a] for r in R]):.2f})" for a in ALPHA))
    txt = "\n".join(L)
    OUT.write_text(txt + "\n", encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="?", default="run")
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--reps", type=int, default=4)
    ar = ap.parse_args()
    if ar.what == "table":
        table()
    else:
        for k in ar.folds:
            fold(k, ar.reps)
