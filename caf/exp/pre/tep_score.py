"""Check before Stage 1 (plan 5 and 15): which score and which promise, on TEP DEVELOPMENT data. Post hoc, not a result for the paper.

Recipe, runs and injected faults of the failure study (T7). Three scores:
  old       e_next / (1 + e_m)
  contrast  (e_next - e_m) / (1 + e_m)
  gate      contrast, counted only if e_m <= tau; tau = 95% quantile over left-out worlds of the largest error a healthy world leaves
Two ways to use the limit c (set on left-out worlds in both):
  one fit   score the new run with the all-worlds fit (as in the study; no proof)
  all fits  blame only if every leave-one-world-out fit agrees (exact promise, plan 6 T1)
Also: n sensors of a normal run move together (a change no single sensor explains): how often is somebody blamed?

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\pre\\tep_score.py      (about 3 min, 5 processes)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import vouch  # noqa: E402
from caf.exp import study_tep as s  # noqa: E402

BT, AL = (0, 1), s.ALPHAS
SCORES, USE = ("old", "contrast", "gate"), ("one fit", "all fits")
MOVE = [(n, d) for n in (2, 3, 5, 10) for d in (6.0, 20.0)]                # n sensors move by d normal SDs


def flat(q):
    return q[..., list(BT), :].reshape(*q.shape[:-2], -1)


def score(q, U, kind, tau):
    e = vouch.distances(q, U)
    t = np.partition(e, 1, axis=-1)[..., :2]
    nxt = np.where(np.arange(e.shape[-1]) == e.argmin(-1)[..., None], t[..., 1:], t[..., :1])
    if kind == "old":
        return nxt / (1 + e)
    b = np.maximum(nxt - e, 0) / (1 + e)
    return np.where(e <= tau, b, 0.0) if kind == "gate" else b


def channels(q, U, ok, kind, tau):
    a = score(flat(q), U, kind, tau)
    a[..., s.EDGE] = 0.0                                                    # boundary rule
    b = score(q[..., 2, :], s.OWN, kind, np.inf)                           # the sensor's own noise floor
    return [np.where(ok[..., None], x, 0.0) for x in (a, b)]


def fold(k):
    Z, f, r, live = s.load()
    A = s.rows(s.hourly(Z))
    N, ref = s.noise(Z[(f == 0) & (r <= 40)])
    N, _ = s.noise(Z, ref)
    ok = np.arange(1, s.HOURS) < live[:, None]
    held = s.FOLDS[k]
    train = [0] + [w for w in range(1, 21) if w not in held]
    fo = s.Fold(A, N, ok, f, r, train, "few")
    U = {e: vouch.unit(s.patterns(fo.cal[e][1], fo.cal[e][2], BT)) for e in train}
    Ua = vouch.unit(s.patterns(fo.D, fo.s, BT))
    left = {e: np.where(fo.ok[e], vouch.distances(flat(fo.cal[e][0]), U[e]).min(-1), 0).max() for e in train}
    q95 = lambda d, e=None: np.quantile([d[w] for w in train if w != e], s.QS, axis=0)        # noqa: E731
    tau, ta = {e: q95(left, e) for e in train}, q95(left)
    par, lim = {}, {}
    for kd in SCORES:
        pk = {e: [c.max() for c in channels(fo.cal[e][0], U[e], fo.ok[e], kd, tau[e])] for e in train}
        g, ga = {e: q95(pk, e) + 1e-6 for e in train}, q95(pk) + 1e-6
        par[kd] = (g, ga)
        V = [vouch.hold(np.maximum(*[c / x for c, x in zip(channels(fo.cal[e][0], U[e], fo.ok[e], kd, tau[e]), g[e])]), 2).max((-1, -2)) for e in train]
        lim[kd] = [vouch.limit(V, al) for al in AL]
    te = np.flatnonzero((r > 40) & np.isin(f, [0] + held))
    h = np.array([4, 8, 12])[(r[te] - 41) % 3]
    keep, base = np.flatnonzero(live[te] >= h + s.MIN_LEFT), A[:, te]

    def run(A2, N2, o):
        """{(score, use): (N, T, J)} with the 2 h wait."""
        out = {}
        for kd in SCORES:
            g, ga = par[kd]
            fits = [(fo.D, fo.s, Ua, ga, ta)] + [(fo.cal[e][1], fo.cal[e][2], U[e], g[e], tau[e]) for e in train]
            S = None
            for i, (D, sc, u, gg, t) in enumerate(fits):
                c = channels(fo.err(A2, N2, D) / sc, u, o, kd, t)
                x = vouch.hold(np.maximum(c[0] / gg[0], c[1] / gg[1]), 2)
                if i == 0:
                    out[kd, "one fit"] = x
                else:
                    S = x if S is None else np.minimum(S, x)
            out[kd, "all fits"] = S
        return out

    clean = run(base, N[te], ok[te])
    false = {(kd, u, ai, w): float((x[f[te] == w].max((-1, -2)) > lim[kd][ai]).mean()) for (kd, u), x in clean.items() for ai in range(len(AL)) for w in held}
    first = lambda x, c: s.first(x.max(-1) > c, x.argmax(-1), h)            # noqa: E731
    null = {(kd, u, ai): first(x, lim[kd][ai]) for (kd, u), x in clean.items() for ai in range(len(AL))}
    g0, rows = np.random.default_rng(1900 + k), []

    def moved(sensors, zs):
        A2, N2 = base.copy(), N[te].copy()
        for j, y in zip(sensors, zs):
            F2 = s.hourly(y)
            A2[:, :, :, j], A2[:, :, :, s.V + j] = np.moveaxis(F2[:, 1:], -1, 0), np.moveaxis(F2[:, :-1], -1, 0)
            N2[:, :, j] = s.noise(y[..., None], ref[j])[0][..., 0]
        return A2, N2

    for j in range(s.J):
        for fi, fam in enumerate(s.FAMS):
            y = s.corrupt(Z[te][:, :, j], fam, h, np.where((r[te] + j) % 2 == 0, 1.0, -1.0), g0)
            for (kd, u), x in run(*moved([j], [y]), ok[te]).items():
                for ai in range(len(AL)):
                    nm = first(x, lim[kd][ai])
                    c = [SCORES.index(kd), USE.index(u), ai]
                    rows.append(np.stack([np.full(len(keep), v) for v in c] + [f[te[keep]], np.full(len(keep), j), np.full(len(keep), fi), nm[keep], null[kd, u, ai][keep]], 1))
    g1, calm, share = np.random.default_rng(7 + k), f[te] == 0, {}
    for n, d in MOVE:
        hit = []
        for _ in range(12):
            J = g1.choice([j for j in range(s.J) if j not in s.EDGE], n, replace=False)
            ys = []
            for j in J:
                y = Z[te][:, :, j].copy()
                for i in range(len(te)):
                    y[i, h[i] * s.H:] += d * g1.choice([-1.0, 1.0])
                ys.append(y)
            hit.append({c: (x[calm].max((-1, -2)) > lim[c[0]][1]).mean() for c, x in run(*moved(J, ys), ok[te]).items()})
        for c in hit[0]:
            share[c + (n, d)] = float(np.mean([z[c] for z in hit]))
    return dict(tau=float(ta), lim=lim, false=false, share=share), np.concatenate(rows).astype(np.int16)


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(5) as ex:
        R, E = zip(*ex.map(fold, range(5)))
    E = np.concatenate(E)
    L = ["TEP development data, recipe T7, post hoc. Averages over the unseen plant faults; 95% intervals over faults. Net right = right name minus the same credit without a fault.",
         "gate tau per fold: " + " ".join(f"{x['tau']:.2f}" for x in R)]
    for si, kd in enumerate(SCORES):
        for ui, u in enumerate(USE):
            for ai in (0, 1, 2):
                x = E[(E[:, 0] == si) & (E[:, 1] == ui) & (E[:, 2] == ai) & (E[:, 3] > 0)]
                d = (x[:, 6] == x[:, 4]).astype(float) - (x[:, 7] == x[:, 4])
                W = np.unique(x[:, 3])
                net = np.array([d[x[:, 3] == w].mean() for w in W])
                b = net[np.random.default_rng(0).integers(0, len(W), (4000, len(W)))].mean(1)
                fam = [np.mean([d[(x[:, 3] == w) & (x[:, 5] == i)].mean() for w in W]) for i in range(len(s.FAMS))]
                fb = np.mean([v for q in R for c, v in q["false"].items() if c[:3] == (kd, u, ai)])
                wr = ((x[:, 6] >= 0) & (x[:, 6] != x[:, 4])).mean()
                ns = np.mean([v for v, n in zip(fam, s.FAMS) if n != "stuck"])
                L.append(f"{kd:8s} {u:8s} promise {AL[ai]:.3f} | net right {net.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}] | without stuck {ns:.3f} | "
                         f"wrong {wr:.3f} | false blame {fb:.3f} | " + " ".join(f"{n} {v:.2f}" for n, v in zip(s.FAMS, fam)))
    L.append("")
    L.append("Several healthy-looking sensors move together in a normal run, promise 0.111: share of runs where somebody is blamed")
    L.append(f"{'':18s}" + " ".join(f"{n}s/{d:.0f}SD".rjust(8) for n, d in MOVE))
    for kd in SCORES:
        for u in USE:
            L.append(f"{kd:8s} {u:8s} " + " ".join(f"{np.mean([x['share'][kd, u, n, d] for x in R]):8.2f}" for n, d in MOVE))
    txt = "\n".join(L)
    (ROOT / "caf" / "results" / "pre" / "tep_score.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"{time.time() - t0:.0f} s")
