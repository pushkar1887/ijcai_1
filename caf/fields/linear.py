"""Step 1 for data where sensors predict each other linearly (plants, air handlers, wells, wearables features).

One batch = dict(A=(B, N, T, C), own={kind: (N, T, M, q)}, ok=(N, T) bool)
    A      rows of B feature groups (for a plant: 0 level, 1 spread); C = inputs + constant (last column)
    own    inside checks, already as "how much too high" values; q per sensor
A sensor m owns the target rows `target[b][m]` (indices of inputs it is predicted at) and all input columns `cols[b][m]`.
"""
from __future__ import annotations

import numpy as np


def witnesses(G, target, ban, npart, nrel, owner_of=None):
    """nrel relations per target, each from partners that the earlier ones did not use (round 2, I5): a broken sensor breaks all of its
    relations, a real change usually only some (structured residuals, Gertler & Singer 1990). Always nrel rows per target.
    owner_of (c,): sensor of every input; with it, a used partner's whole sensor is banned from the later relations."""
    out, ban, J = [], ban.copy(), len(target)
    for r in range(nrel):                                                   # always nrel x J rows: every fit (any set of worlds) has the same
        D = few(G, target, ban, npart)                                      # relations; one without a partner checks the sensor against its mean
        used = D[:, :-1] != 0
        used[np.arange(J), target] = False                                  # the target itself is no partner
        out.append(D)
        if owner_of is not None:                                            # a used partner's whole sensor is out of the later relations;
            S = owner_of[:, None] == np.arange(max(owner_of.max(), 0) + 1)[None]    # inputs of no sensor (-1: commands) can always serve
            used = (used.astype(float) @ S.astype(float) > 0) @ S.T.astype(float) > 0
        ban = ban | used
    return np.concatenate(out)


def _den(d):
    """d floored at 1e-300, and 1 where that is not positive: in float32 the floor is 0, so an input that never moves (variance 0) divided
    by zero and its NaN spread through the selection (found in E2 on LBNL, plan 15). Where d > 0, or in float64, exactly the old floor."""
    d = np.maximum(d, 1e-300)
    return np.where(d > 0, d, 1.0)


def few(G, target, ban, npart, ridge=1e-6):
    """Each target column predicted from at most npart other inputs, greedy on the pooled second moments G (C, C), constant last.
    Returns D (targets, C): error = row @ D.T. An input whose remaining variance is not positive is never a partner."""
    c, J = G.shape[0] - 1, len(target)
    V = G[:c, :c] - np.outer(G[:c, c], G[:c, c]) / G[c, c]
    v0 = np.maximum(np.diag(V).copy(), 1e-300)
    V = np.repeat(V[None], J, 0)
    j, used, sel = np.arange(J), ban.copy(), []
    for _ in range(npart):
        dg = np.einsum("jqq->jq", V)
        gain = np.where(used | (dg <= 0) | (dg < 1e-9 * v0), -1.0, V[j, target] ** 2 / _den(dg))
        q = gain.argmax(1)
        ok = gain[j, q] > 0
        sel.append(np.where(ok, q, -1))
        used[j, q] = True
        x = V[j, :, q]
        V = V - np.where(ok, 1.0, 0.0)[:, None, None] * x[:, :, None] * x[:, None, :] / _den(dg[j, q])[:, None, None]
    D = np.zeros((J, c + 1))
    for a in range(J):
        S = np.array([s[a] for s in sel if s[a] >= 0] + [c])
        D[a, S] = -np.linalg.solve(G[np.ix_(S, S)] + ridge * np.eye(len(S)), G[S, target[a]])
        D[a, target[a]] += 1.0
    return D


def floored(sd, types, res=None, rel=1e-3):
    """Smallest allowed SD per feature, for every method that divides by one (found after E1: a feature that never moved in the training
    worlds got SD 1e-9, so one healthy reading became 1e8 SDs and set the limit). Floor = the feature's resolution where it is known (a share
    of samples moves in steps of one sample), else rel times the median SD of its type (the same reading or check on the other sensors), else
    of all features. A feature that moves more than its floor keeps its SD exactly."""
    sd = np.nan_to_num(np.asarray(sd, float))
    types = np.asarray(types)
    pos = sd[sd > 0]
    fl = np.full(sd.shape, rel * np.median(pos) if len(pos) else 1.0)
    for t in np.unique(types):
        i = types == t
        p = sd[i][sd[i] > 0]
        if len(p):
            fl[i] = rel * np.median(p)
    if res is not None:
        fl = np.maximum(fl, res)
    return np.maximum(sd, fl)


def root_inverse(S, ridge=1e-3):
    """Symmetric inverse square root of a covariance, small directions lifted to ridge times the mean variance."""
    d, V = np.linalg.eigh(S)
    return (V / np.sqrt(np.maximum(d, 0) + ridge * d.mean())) @ V.T


class Linear:
    """Kinds: 'between' (sparse relations), 'joint' (all features of all sensors at once, whitened by the pooled worlds), own inside checks."""
    refit = True
    common = ("joint",)                                                     # kinds that get one common scale instead of one per relation

    def __init__(self, data, M, target, cols, always=(), npart=4, kinds=("between",), may=None, floor=None, copy=None, center=False, flat_kinds=None):
        """data: {world: batch}. target[b]: (M, k) input index predicted for sensor m; cols[b]: (M, k') inputs that sensor m feeds."""
        self.data, self.M, self.target, self.cols, self.always, self.npart = data, M, target, cols, tuple(always), npart
        self.kinds, self.may, self.floor = kinds, may or {}, floor or {}
        self.onesided = tuple(k for k in kinds if k not in ("between", "joint"))
        self.G, self.copy = {}, copy or {}
        for w, d in data.items():
            ok = d["ok"]
            if not ok.any():                                                # an empty world would make every pooled fit NaN, silently
                raise ValueError(f"world {w} has no usable window")
            self.G[w] = [x.T @ x / len(x) for x in (a[ok] for a in d["A"])]
        self.center = None
        if center:                                                          # typical value of every inside check, per world
            self.center = {w: {k: np.nan_to_num(np.nanmedian(np.where(d["ok"][..., None, None], d["own"][k], np.nan), (0, 1))) for k in self.onesided} for w, d in data.items()}
        self.flat_kinds = self.onesided if flat_kinds is None else flat_kinds                      # inside checks that enter the joint features
        self.J = {}
        if "joint" in kinds:
            for w, d in data.items():
                x = self.flat(d)
                x = x[np.isfinite(x).all(-1)]
                x = np.c_[x, np.ones(len(x))]
                self.J[w] = x.T @ x / len(x)
        self.own = []                                                       # inputs of the same sensor are never partners
        for b in range(len(target)):
            ban = np.zeros((target[b].size, self.G[w][b].shape[0] - 1), bool)
            for r, m in enumerate(np.repeat(np.arange(M), target[b].shape[1])):
                ban[r, cols[b][m]] = True
            self.own.append(ban)

    def fit(self, worlds):
        W = list(self.always) + [w for w in worlds if w not in self.always]
        D = []
        for b in range(len(self.target)):
            ban = self.own[b]
            if self.copy:
                ban = ban | np.min([self.copy[w][b] for w in W], 0)
            G = sum(self.G[w][b] for w in W) / len(W)
            nrel = getattr(self, "nrel", 1)                                 # round 2 (I5); 1 = the frozen method
            if nrel == 1:
                D.append(few(G, self.target[b].ravel(), ban, self.npart))
            else:
                own = np.full(G.shape[0] - 1, -1)
                for m, c in enumerate(self.cols[b]):
                    own[c] = m
                D.append(witnesses(G, self.target[b].ravel(), ban, self.npart, nrel, own))
        mid = None if self.center is None else {k: np.median([self.center[w][k] for w in W], 0) for k in self.center[W[0]]}
        joint = None
        if self.J:
            G = sum(self.J[w] for w in W) / len(W)
            mu = G[-1, :-1]
            S = G[:-1, :-1] - np.outer(mu, mu)
            sd = floored(np.sqrt(np.maximum(np.diag(S), 0)), self.col_types, self.col_res)
            joint = mu, sd, root_inverse(S / np.outer(sd, sd))
        return D, mid, joint

    def errors(self, model, d):
        D, mid, joint = model
        bad = ~d["ok"][..., None]
        out = {}
        for k in self.kinds:
            if k == "joint":
                out[k] = np.nan_to_num((self.flat(d) - joint[0]) / joint[1]) @ joint[2]
                out[k][~d["ok"]] = np.nan
                continue
            x = np.concatenate([a @ m.T for a, m in zip(d["A"], D)], -1) if k == "between" else (d["own"][k] - (0 if mid is None else mid[k])).reshape(*d["ok"].shape, -1)
            out[k] = np.where(bad, np.nan, x)
        return out

    def patterns(self, model):
        D, out = model[0], {}
        P = [m.shape[0] for m in D]
        S = np.zeros((self.M, sum(P), sum(c.shape[1] for c in self.cols)))
        r = c0 = 0
        for m, c in zip(D, self.cols):
            for a in range(self.M):
                S[a, r:r + m.shape[0], c0:c0 + c.shape[1]] = m[:, c[a]]
            r, c0 = r + m.shape[0], c0 + c.shape[1]
        out["between"] = S
        if model[2] is not None:
            own, r = self.owner, np.bincount(self.owner).max()
            out["joint"] = np.zeros((self.M, len(own), r))
            for a in range(self.M):
                i = np.flatnonzero(own == a)
                out["joint"][a, :, : len(i)] = model[2][2][:, i]
        for k in self.kinds:
            if k not in ("between", "joint"):
                q = next(iter(self.data.values()))["own"][k].shape[-1]
                E = np.zeros((self.M, self.M * q, q))
                for a in range(self.M):
                    E[a, a * q:(a + 1) * q] = np.eye(q)
                out[k] = E
        return out

    def activity(self, d):
        """(N, T, A) activity signals for core.Options.context (R4-B, plan 5.13): the columns act = (group, columns) of A, NaN where not ok."""
        if not hasattr(self, "act"):
            raise AttributeError(f"{type(self).__name__} has no act = (group of A, columns): the field must set it to use Options.context")
        b, cols = self.act
        return np.where(d["ok"][..., None], d["A"][b][..., cols], np.nan).astype(float)

    # ---- what the baselines see
    @property
    def owner(self):
        M = self.M
        o = [np.repeat(np.arange(M), t.shape[1]) for t in self.target]
        d = next(iter(self.data.values()))
        return np.concatenate(o + [np.repeat(np.arange(M), d["own"][k].shape[-1]) for k in self.flat_kinds])

    def flat(self, d):
        x = [a[..., t.ravel()] for a, t in zip(d["A"], self.target)] + [d["own"][k].reshape(*d["ok"].shape, -1) for k in self.flat_kinds]
        return np.where(d["ok"][..., None], np.concatenate(x, -1), np.nan)

    @property
    def col_types(self):
        """Type of every flat feature: the same reading or check on every sensor shares one type (columns are sensor after sensor)."""
        d, out, at = next(iter(self.data.values())), [], 0
        for t in self.target:
            out.append(at + np.tile(np.arange(t.shape[1]), self.M))
            at += t.shape[1]
        for k in self.flat_kinds:
            q = d["own"][k].shape[-1]
            out.append(at + np.tile(np.arange(q), self.M))
            at += q
        return np.concatenate(out)

    @property
    def col_res(self):
        """Resolution of every flat feature where the field states one (self.res = {kind: (q,)}), else 0."""
        d, res = next(iter(self.data.values())), getattr(self, "res", {}) or {}
        out = [np.zeros(t.size) for t in self.target]
        out += [np.tile(np.asarray(res.get(k, np.zeros(d["own"][k].shape[-1])), float), self.M) for k in self.flat_kinds]
        return np.concatenate(out)
