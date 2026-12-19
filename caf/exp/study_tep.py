"""VOUCH failure study, TEP half (plan "VOUCH failure study", definitions fixed before any output). Development data only:
the TRAINING split (runs 1-40 fit and certificate, runs 41-50 test).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\study_tep.py [--smoke]
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from caf import vouch  # noqa: E402
from caf.data.tep import VARS  # noqa: E402

OUT = ROOT / "caf" / "results" / "study" / "tep"
J, V, H, HOURS = 41, 52, 20, 24                                        # sensors, variables, samples per hour, hours
FOLDS = [[1, 6, 11, 16], [2, 7, 12, 17], [3, 8, 13, 18], [4, 9, 14, 19], [5, 10, 15, 20]]
ALPHAS = (1 / 18, 2 / 18, 0.2, 0.3)
FAMS = ("bias3", "bias6", "bias10", "drift6", "stuck", "noise3")
HORIZON, NPART, QS, EPS = 8, 4, 0.95, 0.05
CONST = 2 * V
STEPS = {"T0": dict(blocks=1, rule="any", layered=False, wait=0), "T1": dict(blocks=1, rule="vouch", layered=False, wait=0),
         "T2": dict(blocks=1, rule="vouch", layered=True, wait=0), "T3": dict(blocks=2, rule="vouch", layered=True, wait=0),
         "T4 W=2": dict(blocks=2, rule="vouch", layered=True, wait=2), "T4 W=4": dict(blocks=2, rule="vouch", layered=True, wait=4)}


# ------------------------------------------------------------------------------------------------ data
def load():
    d = np.load(ROOT / "data" / "proc" / "tep" / "train.npz")
    X, f, r, on = d["X"].astype(float), d["fault"].astype(int), d["run"].astype(int), int(d["onset"])
    n = X[(f == 0) & (r <= 40)].reshape(-1, V)
    return ((X - n.mean(0)) / (n.std(0) + 1e-9))[:, on: on + H * HOURS], f, r


def hourly(Z):
    """(N, HOURS*H, ...) samples -> level and spread per hour (N, HOURS, ..., 2)."""
    w = Z.reshape(Z.shape[0], HOURS, H, *Z.shape[2:])
    return np.stack([w.mean(2), np.log(w.std(2) + EPS)], -1)


def rows(F):
    """(N, HOURS, V, 2) -> (2, N, HOURS-1, 2V+1): this hour, the hour before, constant."""
    A = np.concatenate([F[:, 1:], F[:, :-1]], 2)
    return np.moveaxis(np.concatenate([A, np.ones_like(A[:, :, :1])], 2), -1, 0)


# ------------------------------------------------------------------------------------------------ relations
def copies(F, idx):
    """(V, V) True where two variables are exact copies (|corr| > .999) in every world of idx."""
    return np.min([np.abs(np.corrcoef(F[i, :, :, 0].reshape(-1, V).T)) for i in idx], 0) > 0.999


def few(M, ban):
    """Each sensor from at most NPART others (greedy on the pooled Gram M). Returns D (J, 2V+1): error = row @ D.T."""
    C = M[:CONST, :CONST] - np.outer(M[:CONST, CONST], M[:CONST, CONST]) / M[CONST, CONST]
    var0 = np.diag(C).copy()
    C = np.repeat(C[None], J, 0)
    j = np.arange(J)
    sel = np.zeros((J, NPART), int)
    used = ban.copy()
    for k in range(NPART):
        dg = np.einsum("jqq->jq", C)
        gain = np.where(used | (dg < 1e-9 * var0), -1.0, C[j, j] ** 2 / np.maximum(dg, 1e-12))
        q = gain.argmax(1)
        sel[:, k] = q
        used[j, q] = True
        c = C[j, :, q]
        C = C - c[:, :, None] * c[:, None, :] / dg[j, q][:, None, None]
    S = np.concatenate([sel, np.full((J, 1), CONST)], 1)
    return coef(M, S)


def coef(M, S):
    A = M[S[:, :, None], S[:, None, :]] + 1e-6 * np.eye(S.shape[1])
    b = np.linalg.solve(A, M[S, np.arange(J)[:, None]][..., None])[..., 0]
    D = np.zeros((J, CONST + 1))
    D[np.arange(J)[:, None], S] = -b
    D[np.arange(J), np.arange(J)] += 1.0
    return D


def dense(M, ban):
    D = np.zeros((J, CONST + 1))
    for j in range(J):
        S = np.r_[np.flatnonzero(~ban[j]), CONST]
        D[j, S] = -np.linalg.solve(M[np.ix_(S, S)] + 1e-6 * np.eye(len(S)), M[S, j])
        D[j, j] = 1.0
    return D


class Fold:
    """Everything learned from the 17 training worlds of one fold. kind: 'few' (all training worlds) or 'usual' (normal data only)."""

    def __init__(self, A, f, r, copy, train, kind="few"):
        self.train, self.kind = train, kind
        fit = r <= 40
        self.idx = {w: np.flatnonzero((f == w) & fit) for w in train}
        self.G = [{w: (lambda x: x.T @ x / len(x))(A[b][self.idx[w]].reshape(-1, CONST + 1)) for w in train} for b in (0, 1)]
        ban = np.zeros((J, CONST), bool)
        for j in range(J):
            same = np.flatnonzero(copy[j] | (np.arange(V) == j))
            ban[j, same] = ban[j, V + same] = True
        self.ban = ban
        self.D = self.fit(())
        one = {w: self.fit((w,)) for w in train}
        self.peak = {w: self.peaks(A, one[w], w) for w in train}                # leave-one-world-out peak per relation
        self.s = self.scale([self.peak[w] for w in train])
        self.cal = {}                                                           # errors of each training world, never seen by its fit
        pair = {}
        for x, e in enumerate(train):
            for g in train[:x]:
                D = self.fit((e, g))
                pair[e, g], pair[g, e] = self.peaks(A, D, g), self.peaks(A, D, e)   # pair[out, in]: peak of world `in`
        for e in train:
            s = self.scale([pair[e, g] for g in train if g != e])
            self.cal[e] = (self.err(A[:, self.idx[e]], one[e]) / s, one[e], s)

    def fit(self, out):
        W = [0] if self.kind == "usual" else [w for w in self.train if w not in out]
        f = dense if self.kind == "usual" else few
        return np.stack([f(sum(self.G[b][w] for w in W) / len(W), self.ban) for b in (0, 1)])

    @staticmethod
    def err(A, D):
        """(2, N, T, 2V+1) -> (N, T, 2, J)"""
        return np.stack([A[b] @ D[b].T for b in (0, 1)], -2)

    def peaks(self, A, D, w):
        return np.abs(self.err(A[:, self.idx[w]], D)).max((0, 1))               # (2, J)

    @staticmethod
    def scale(p):
        return np.quantile(np.array(p), QS, axis=0) + 1e-9


def patterns(D, s, blocks):
    """(J, J*blocks, blocks): what a constant offset of sensor m's level / spread does to every relation (unnormalised)."""
    S = np.zeros((J, J * blocks, blocks))
    for b in range(blocks):
        S[:, b * J: (b + 1) * J, b] = ((D[b][:, :J] + D[b][:, V: V + J]) / s[b][:, None]).T
    return S


class Rule:
    """One step of the ladder: turns scaled errors into blames and sets its own limit."""

    def __init__(self, fold, blocks, rule, layered, wait):
        self.b, self.rule, self.wait = blocks, rule, wait
        self.S = patterns(fold.D, fold.s, blocks)
        self.U = vouch.unit(self.S)
        w = []
        for e in fold.train:
            q, D, s = fold.cal[e]
            w.append(self.peak(q, vouch.unit(patterns(D, s, blocks))))
        self.worlds = w if layered else [np.array([x.max()]) for x in w]

    def flat(self, q):
        return q[..., : self.b, :].reshape(*q.shape[:-2], -1)

    def peak(self, q, U):
        q = self.flat(q)
        return np.abs(q).max((-1, -2)) if self.rule == "any" else vouch.hold(vouch.scores(q, U), self.wait).max((-1, -2))

    def read(self, q):
        """(N, T) strength and (N, T) best sensor; for 'any' also the error left after removing the best sensor."""
        q = self.flat(q)
        if self.rule == "any":
            m = vouch.distances(q, self.U).argmin(-1)
            P = self.S[:, :, 0]
            a = np.einsum("...p,...p->...", q, P[m]) / (P ** 2).sum(1)[m]
            return np.abs(q).max(-1), m, np.abs(q - a[..., None] * P[m]).max(-1)
        s = vouch.hold(vouch.scores(q, self.U), self.wait)
        return s.max(-1), s.argmax(-1), None

    def blame(self, read, c):
        v, m, left = read
        return (v > c) if left is None else (v > c) & (left <= c)


# ------------------------------------------------------------------------------------------------ sensor faults
def corrupt(z, fam, h, sign, g):
    """z (n, samples) one sensor in normal SDs; fault from hour h[i] to the end."""
    y, t = z.copy(), np.arange(z.shape[1])
    for i in range(len(z)):
        a = h[i] * H
        if fam.startswith("bias"):
            y[i, a:] += sign[i] * float(fam[4:])
        elif fam == "drift6":
            y[i, a:] += sign[i] * 6.0 * np.minimum((t[a:] - a + 1) / (HORIZON * H), 1.0)
        elif fam == "stuck":
            y[i, a:] = y[i, a - 1]
        elif fam == "noise3":
            y[i, a:] += 3.0 * g.normal(size=len(t) - a)
        else:
            raise ValueError(fam)
    return y


def first(bl, m, h):
    """Name of the first blame in the HORIZON hours from the start (-1: none). Window index t covers hour t+1."""
    out = np.full(len(bl), -1)
    for i in range(len(bl)):
        k = np.flatnonzero(bl[i, h[i] - 1: h[i] - 1 + HORIZON])
        if len(k):
            out[i] = m[i, h[i] - 1 + k[0]]
    return out


# ------------------------------------------------------------------------------------------------ one fold
def run_fold(a):
    k, smoke = a
    Z, f, r = load()
    F = hourly(Z)
    A = rows(F)
    held = FOLDS[k]
    train = [0] + [w for w in range(1, 21) if w not in held]
    copy = copies(F, [(f == w) & (r <= 40) for w in train])
    te = np.flatnonzero((r > 40) & np.isin(f, [0] + held))
    h = np.array([4, 8, 12])[(r[te] - 41) % 3]
    base = A[:, te]
    sens = range(0, J, 10) if smoke else range(J)
    res = dict(fold=k, test=[[int(f[i]), int(r[i])] for i in te], limits={}, false={}, eps=[], autopsy=[], partners={})
    steps = {n: ("few", c) for n, c in STEPS.items()}
    steps.update({f"usual {n}": ("usual", STEPS[n]) for n in ("T3", "T4 W=2", "T4 W=4")})
    folds = {kd: Fold(A, f, r, copy, train, kd) for kd in ("few", "usual")}
    rules = {n: (folds[kd], Rule(folds[kd], **c)) for n, (kd, c) in steps.items()}
    lim = {n: [vouch.limit(ru.worlds, al) for al in ALPHAS] for n, (_, ru) in rules.items()}
    res["limits"] = lim
    clean = {}
    for n, (fo, ru) in rules.items():
        rd = ru.read(fo.err(base, fo.D) / fo.s)
        clean[n] = [(lambda b: (b, first(b, rd[1], h)))(ru.blame(rd, c)) for c in lim[n]]
        res["false"][n] = [[dict(world=int(f[i]), run=int(r[i]), any=bool(b[x].any()), hours=int(b[x].sum()),
                                 names=[VARS[m] for m in np.unique(rd[1][x][b[x]])]) for x, i in enumerate(te)] for b, _ in clean[n]]
    g = np.random.default_rng(1900 + k)
    for j in sens:
        for fam in FAMS:
            sign = np.where((r[te] + j) % 2 == 0, 1.0, -1.0)
            y = corrupt(Z[te][:, :, j], fam, h, sign, g)
            F2 = F[te].copy()
            F2[:, :, j] = hourly(y)
            A2 = rows(F2)
            for n, (fo, ru) in rules.items():
                rd = ru.read(fo.err(A2, fo.D) / fo.s)
                for ai, c in enumerate(lim[n]):
                    nm = first(ru.blame(rd, c), rd[1], h)
                    for x, i in enumerate(te):
                        res["eps"].append((n, ai, int(f[i]), int(r[i]), j, fam, int(nm[x]), int(clean[n][ai][1][x])))
    fo, ru = rules["T3"]                                                        # autopsy on untouched runs of the unseen faults
    q = fo.err(base, fo.D) / fo.s
    e = np.sort(vouch.distances(ru.flat(q), ru.U), -1)
    top = vouch.distances(ru.flat(q), ru.U).argmin(-1)
    for w in held + [0]:
        x = np.flatnonzero(f[te] == w)
        for t in range(HOURS - 1):
            nm, ct = np.unique(top[x, t], return_counts=True)
            res["autopsy"].append(dict(world=w, hour=t + 1, level_broken=float((np.abs(q[x, t, 0]) > 1).sum(-1).mean()),
                                       spread_broken=float((np.abs(q[x, t, 1]) > 1).sum(-1).mean()),
                                       size=float(np.linalg.norm(ru.flat(q)[x, t], axis=-1).mean()), e1=float(e[x, t, 0].mean()),
                                       e2=float(e[x, t, 1].mean()), top=VARS[nm[ct.argmax()]], top_share=float(ct.max() / len(x))))
    inv = VARS + [v + "(t-1)" for v in VARS] + ["1"]
    res["partners"] = {VARS[j]: {b: [inv[c] for c in np.flatnonzero(folds["few"].D[i, j]) if c not in (j, CONST)]
                                 for i, b in enumerate(("level", "spread"))} for j in range(J)}
    res["scale"] = {VARS[j]: folds["few"].s[:, j].round(3).tolist() for j in range(J)}
    res["worlds"] = {n: {int(w): np.round(p, 3).tolist() for w, p in zip(train, ru.worlds)} for n, (_, ru) in rules.items()}
    return res


# ------------------------------------------------------------------------------------------------ summary
def summarise(R):
    L, names = [], list(R[0]["limits"])
    eps = np.array([(names.index(e[0]), e[1], e[2], e[3], e[4], FAMS.index(e[5]), e[6], e[7]) for q in R for e in q["eps"]])
    g = np.random.default_rng(0)
    boot = g.integers(0, 20, (2000, 20))
    L.append("TEP. Promise = at most this share of runs (a day of a process fault never seen) with any false blame. Averages over faults.")
    L.append(f"{'step':14s} {'promise':>7s} | {'false blame, unseen fault':>26s} {'normal':>6s} | {'right':>6s} {'wrong':>6s} {'NET RIGHT (unseen fault)':>26s} {'normal':>6s} | net right by family: "
             + " ".join(f"{x:>7s}" for x in FAMS) + " | limit")
    table = {}
    for ni, n in enumerate(names):
        for ai, al in enumerate(ALPHAS):
            fb = [np.mean([z["any"] for q in R for z in q["false"][n][ai] if z["world"] == w]) for w in range(21)]
            E = eps[(eps[:, 0] == ni) & (eps[:, 1] == ai)]
            ok, pl = (E[:, 6] == E[:, 4]).astype(float), (E[:, 7] == E[:, 4]).astype(float)
            wr = ((E[:, 6] >= 0) & (E[:, 6] != E[:, 4])).astype(float)
            net = np.array([(ok - pl)[E[:, 2] == w].mean() for w in range(21)])
            u = E[:, 2] > 0
            fam = [np.mean([(ok - pl)[(E[:, 2] == w) & (E[:, 5] == i)].mean() for w in range(1, 21)]) for i in range(len(FAMS))]
            ci = np.quantile(net[1:][boot].mean(1), [.025, .975])
            cf = np.quantile(np.array(fb[1:])[boot].mean(1), [.025, .975])
            row = dict(false=float(np.mean(fb[1:])), false_ci=cf.tolist(), false_normal=float(fb[0]), right=float(ok[u].mean()),
                       wrong=float(wr[u].mean()), net=float(net[1:].mean()), net_ci=ci.tolist(), net_normal=float(net[0]),
                       family=dict(zip(FAMS, map(float, fam))), by_world=dict(zip(map(str, range(21)), map(float, fb))),
                       limit=[q["limits"][n][ai] for q in R])
            table[f"{n}|{al:.3f}"] = row
            L.append(f"{n:14s} {al:7.3f} | {row['false']:8.3f} [{cf[0]:.3f}, {cf[1]:.3f}] {row['false_normal']:6.3f} | {row['right']:6.3f} {row['wrong']:6.3f} "
                     f"{row['net']:8.3f} [{ci[0]:.3f}, {ci[1]:.3f}] {row['net_normal']:6.3f} | {'':21s}" + " ".join(f"{x:7.3f}" for x in fam)
                     + " | " + " ".join(f"{x:.2f}" for x in row["limit"]))
        L.append("")
    L.append("Autopsy (T3 relations, untouched runs of each fault while it was held out). broken = relations over their scale (level+spread of 82).")
    L.append("e1 = unexplained if the best single sensor is broken; e2 = same for the runner-up. One-sensor look = small e1, large e2.")
    for w in range(21):
        a = [z for q in R for z in q["autopsy"] if z["world"] == w and (w or q["fold"] == 0)]
        pick = {z["hour"]: z for z in a}
        fbw = {n: table[f"{n}|{ALPHAS[1]:.3f}"]["by_world"][str(w)] for n in ("T0", "T2", "T3", "T4 W=4")}
        L.append(f"  fault {w:2d} | " + " | ".join(f"h{t}: broken {pick[t]['level_broken']:4.1f}+{pick[t]['spread_broken']:4.1f} e1 {pick[t]['e1']:6.1f} e2 {pick[t]['e2']:6.1f} {pick[t]['top']:>8s} {pick[t]['top_share']:.1f}"
                                                   for t in (2, 8, 20)) + " | false blame at 0.111: " + " ".join(f"{n} {v:.1f}" for n, v in fbw.items()))
    return "\n".join(L), table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ar = ap.parse_args()
    t0 = time.time()
    out = OUT / "smoke" if ar.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(5) as ex:
        R = list(ex.map(run_fold, [(k, ar.smoke) for k in range(5)]))
    txt, table = summarise(R)
    (out / "summary.txt").write_text(txt + "\n", encoding="utf-8")
    (out / "table.json").write_text(json.dumps(table, indent=1), encoding="utf-8")
    (out / "folds.json").write_text(json.dumps(R), encoding="utf-8")
    print(txt.encode("ascii", "replace").decode())
    print(f"{time.time() - t0:.0f} s")
