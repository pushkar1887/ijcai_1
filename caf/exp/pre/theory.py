"""Check before Stage 1 (plan 6): do the four theory statements hold in simulation? Known answers only, no real data.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\pre\\theory.py      (about 3 min)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from caf import core, recipe, vouch  # noqa: E402

g, L = np.random.default_rng(1), []


def say(x):
    L.append(x)
    print(x, flush=True)


# ---- T1: worlds differ in their true coefficients; the fit pools worlds; peak = largest error of a run
def world(d, n, T, tau):
    X = g.normal(size=(n, T, d))
    return X, X @ (1 + tau * g.normal(size=d)) + .3 * g.normal(size=(n, T))


def fit(ws, d):
    return np.linalg.lstsq(np.concatenate([w[0].reshape(-1, d) for w in ws]), np.concatenate([w[1].ravel() for w in ws]), rcond=None)[0]


def peak(w, b):
    return np.abs(w[1] - w[0] @ b).max(1)


def t1(K, d, n, T, tau, al):
    W = [world(d, n, T, tau) for _ in range(K + 1)]
    tr, te = W[:K], W[K]
    loo = [fit(tr[:k] + tr[k + 1:], d) for k in range(K)]
    V = [peak(tr[k], loo[k]) for k in range(K)]
    c, full, h = vouch.limit(V, al), fit(tr, d), K // 2
    half = fit(tr[:h], d)
    bad = (te[0], te[1] + 4.0)
    every = lambda w: (np.min([peak(w, b) for b in loo], 0) > c).mean()      # noqa: E731
    return (peak(te, full) > c).mean(), every(te), (peak(te, half) > vouch.limit([peak(w, half) for w in tr[h:]], al)).mean(), (peak(bad, full) > c).mean(), every(bad)


say("T1. Share of healthy runs blamed in a new world (must be <= alpha for 'all fits' and 'split'), and hits on a fault of size 4")
for K, d, n, T, tau, al in ((9, 3, 4, 20, .3, .1), (9, 3, 4, 20, .3, .2), (16, 6, 4, 20, .3, .1), (40, 14, 4, 20, .3, .1), (9, 14, 1, 2, .3, .2), (9, 17, 1, 2, .05, .2)):
    r = np.array([t1(K, d, n, T, tau, al) for _ in range(2000)])
    m, e = r.mean(0), r.std(0) / len(r) ** .5
    note = "" if 1 / (K - K // 2 + 1) <= al else " (too few worlds for a split at this alpha)"
    say(f"  K={K:2d} coefficients={d:2d} rows/world={n * T:2d} alpha={al:.2f}: one fit {m[0]:.3f}+-{e[0]:.3f} | all fits {m[1]:.3f}+-{e[1]:.3f} | split {m[2]:.3f}+-{e[2]:.3f}{note} | hits: one fit {m[3]:.2f}, all fits {m[4]:.2f}")


# ---- T2: a fault of size a in direction u, healthy part of size rho. Scored by the method's own code (core.Part.raw) with the recipe's
#      ratio score and gate, so the check covers what the experiments run.
OPT = recipe.WEARABLES


def scores(q, U, tau):
    p = core.Part("t", 1, np.ones(q.size), np.ones(len(U), bool), [(np.arange(len(U))[:, None], core.basis(U))], tau=tau)
    return p.raw(q[None], OPT)[0][0]


P, M, bad = 24, 8, 0
for _ in range(4000):
    U = np.stack([np.linalg.qr(g.normal(size=(P, 2)))[0] for _ in range(M)])
    m = g.integers(M)
    u = U[m] @ g.normal(size=2)
    u /= np.linalg.norm(u)
    theta, rho, c = np.delete(vouch.distances(u, U), m).min(), g.uniform(.05, 2), g.uniform(.2, 3)
    z = g.normal(size=P)
    q = ((1 + rho) * c + rho) / theta * 1.0001 * u + rho * z / np.linalg.norm(z)
    B = scores(q, U, tau=rho * 1.0001)
    bad += not (B[m] > c and (np.delete(B, m) == 0).all() and vouch.distances(q, U)[m] <= rho + 1e-9)
worst = 0.0
for _ in range(2000):
    Q = np.linalg.qr(g.normal(size=(P, 2)))[0]
    U = np.stack([Q, Q] + [np.linalg.qr(g.normal(size=(P, 2)))[0] for _ in range(4)])
    z = g.normal(size=P)
    worst = max(worst, scores(10 ** g.uniform(0, 5) * (Q @ g.normal(size=2)) + z / np.linalg.norm(z), U, tau=1.0001)[:2].max())
say(f"T2. Ratio score and clear gate of the recipe. Faults above the size bound that were not named, or where another sensor was: {bad} of 4000")
say(f"    Two sensors with the same pattern, any fault size, healthy part 1: largest score {worst:.3f} (must be at most 1)")

# ---- T3: healthy worlds look like the fault with probability pi; best possible test (Neyman-Pearson)
for pi, al in ((.2, .1), (.3, .05), (.5, .1)):
    h = np.where(g.random(400000) < pi, g.normal(3, 1, 400000), g.normal(0, 1, 400000))
    lr = lambda x: 1 / (pi + (1 - pi) * np.exp(-(3 * x - 4.5)))             # noqa: E731
    say(f"T3. pi={pi:.2f} alpha={al:.2f}: best possible hit rate {(lr(g.normal(3, 1, 400000)) > np.quantile(lr(h), 1 - al)).mean():.3f}, ceiling alpha/pi {al / pi:.3f}")

# ---- T4: trust falls fast and returns slowly; loss = worst healthy sensor's mean trust lost
GRID = np.geomspace(.05, 200, 160)


def lost(B, c, down=.8, up=.05):
    u = np.clip(2 - B / c, 0, 1)
    r, out = np.ones(B.shape[:-1]), np.zeros(B.shape[:-1])
    for t in range(B.shape[-1]):
        d = u[..., t] - r
        r = r + np.where(d < 0, down, up) * d
        out += 1 - r
    return (out / B.shape[-1]).max(-1).mean()


pool = []
for _ in range(1200):
    B = np.exp(.8 * g.normal()) * np.abs(g.standard_t(4, size=(4, 3, 60)).cumsum(-1)) / np.arange(1, 61) ** .5
    pool.append([lost(B, c) for c in GRID])
pool = np.array(pool)
say(f"T4. Times the loss went up when the limit went up (must be 0): {(np.diff(pool, axis=1) > 1e-12).sum()}")
for K, al in ((9, .1), (17, .1), (40, .05)):
    v = []
    for _ in range(6000):
        i = g.choice(len(pool), K + 1, replace=False)
        ok = (pool[i[:K]].sum(0) + 1) / (K + 1) <= al + 1e-12
        v.append(pool[i[K], ok.argmax()] if ok.any() else 0.0)
    say(f"    K={K:2d} alpha={al:.2f}: average trust wrongly taken in a new world {np.mean(v):.3f}")
(ROOT / "caf" / "results" / "pre" / "theory.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
