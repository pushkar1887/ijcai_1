"""B1 to B4: methods without training loops. All see the same windows, worlds and features as VOUCH.

Every method offers fit(fd, worlds) -> model and score(fd, model, batch) -> (N, T, M); larger = more reason to blame that sensor.
fd.flat(batch) gives the per-window features (N, T, P) (own readings and own inside checks), fd.owner says which sensor a feature belongs to.
"""
from __future__ import annotations

import numpy as np

from caf.fields.linear import floored


def pooled(fd, worlds):
    """Features of all healthy training windows, every world with the same total weight."""
    X, w = [], []
    for k in worlds:
        x = fd.flat(fd.data[k])
        x = x[np.isfinite(x).any(-1)]
        X.append(x)
        w.append(np.full(len(x), 1 / max(len(x), 1)))
    X, w = np.concatenate(X), np.concatenate(w)
    mu = np.nansum(X * w[:, None], 0) / np.maximum((np.isfinite(X) * w[:, None]).sum(0), 1e-12)
    sd = np.sqrt(np.nansum((X - mu) ** 2 * w[:, None], 0) / np.maximum((np.isfinite(X) * w[:, None]).sum(0), 1e-12))
    sd = floored(sd, fd.col_types, getattr(fd, "col_res", None))           # the same smallest SD as VOUCH's joint relation (was + 1e-9)
    return mu, sd, np.nan_to_num((X - mu) / sd), w / w.sum()


def wquant(v, w, q):
    o = np.argsort(v)
    return float(v[o][min(np.searchsorted(np.cumsum(w[o]), q), len(v) - 1)])


class Simple:
    """B1: every sensor against its own normal range, inside checks included."""
    name = "B1 simple checks"

    def fit(self, fd, worlds):
        return pooled(fd, worlds)[:2]

    def score(self, fd, m, b):
        z = np.nan_to_num(np.abs((fd.flat(b) - m[0]) / m[1]))
        return np.stack([z[..., fd.owner == k].max(-1) for k in range(fd.M)], -1)


class Count:
    """B2: relations of one sensor broken and no others = that sensor; others too = the world (Alippi 2013, LaRosa 2022).
    A relation is broken when its error leaves the 99% range of the pooled training windows."""
    name = "B2 count rule"

    @staticmethod
    def _kinds(fd):
        return [k for k in fd.kinds if k != "copy"]                         # R4-A's copy check is VOUCH's alone (plan 5.13)

    def _err(self, fd, model, b):
        R = fd.errors(model, b)
        return np.concatenate([np.maximum(R[k], 0) if k in fd.onesided else np.abs(R[k]) for k in self._kinds(fd)], -1)

    def fit(self, fd, worlds):
        model = fd.fit(worlds)
        E = [self._err(fd, model, fd.data[k]).reshape(-1, sum(p.shape[1] for p in (fd.patterns(model)[k] for k in self._kinds(fd)))) for k in worlds]
        with np.errstate(all="ignore"):
            s = np.nanmean([np.nanquantile(np.where(np.isfinite(e), e, np.nan), .99, axis=0) for e in E], 0)
        who = np.concatenate([np.abs(fd.patterns(model)[k]).sum(-1) > 1e-9 for k in self._kinds(fd)], 1)
        return model, np.nan_to_num(s, nan=np.inf) + 1e-6, who

    def score(self, fd, m, b):
        q = np.nan_to_num(self._err(fd, m[0], b) / m[1])
        a = np.stack([np.where(w, q, 0).max(-1) for w in m[2]], -1)         # worst relation that involves the sensor
        o = np.stack([np.where(w, 0, q).max(-1) for w in m[2]], -1)         # worst relation that does not
        return np.where(o <= 1, a, 0.0)


class Reconstruct:
    """B3 and B4: one Gaussian or PCA model of the pooled training windows. A sensor is blamed if leaving it out brings the index back under
    its 99% limit (Dunia & Qin 1998; contributions of Alcala & Qin 2009), score = the index itself.
    kind 'pca': residual space, components by the smallest unreconstructed variance. kind 'reg': every sensor estimated from all others,
    remove the suspect and test again (Kullaa 2011, 2013), which for a Gaussian model is the same step with the inverse covariance."""

    def __init__(self, kind):
        self.kind, self.name = kind, {"pca": "B3 PCA + reconstruction", "reg": "B4 regression, remove and re-test"}[kind]

    def fit(self, fd, worlds):
        mu, sd, Z, w = pooled(fd, worlds)
        S = (Z * w[:, None]).T @ Z + 1e-6 * np.eye(Z.shape[1])
        d, V = np.linalg.eigh(S)
        if self.kind == "reg":
            Phi = V / np.maximum(d, 1e-3 * d.max() / len(d)) @ V.T
        else:
            best = None
            for n in range(1, len(d)):                                      # number of residual directions
                C = V[:, :n] @ V[:, :n].T
                c = np.diag(C)
                u = np.where(c > 1e-6, ((C @ S) * C).sum(1) / np.maximum(c, 1e-6) ** 2, np.diag(S))     # variance of the reconstruction error
                v = np.minimum(u / np.diag(S), 1e6).sum()
                if best is None or v < best[0]:
                    best = (v, C)
            Phi = best[1]
        G = []
        for k in range(fd.M):
            i = np.flatnonzero(fd.owner == k)
            G.append((i, np.linalg.pinv(Phi[np.ix_(i, i)], rcond=1e-6)))
        m = dict(mu=mu, sd=sd, Phi=Phi, G=G)
        t = self._index(m, Z)
        m["lim"] = wquant(t[0], w, .99)
        return m

    @staticmethod
    def _index(m, Z):
        y = Z @ m["Phi"]
        t = np.maximum((y * Z).sum(-1), 0)
        return t, np.stack([((y[..., i] @ P) * y[..., i]).sum(-1) for i, P in m["G"]], -1)

    def score(self, fd, m, b):
        t, c = self._index(m, np.nan_to_num((fd.flat(b) - m["mu"]) / m["sd"]))
        k = c.argmax(-1)
        good = t - np.take_along_axis(c, k[..., None], -1)[..., 0] <= m["lim"]
        out = np.zeros(c.shape)
        np.put_along_axis(out, k[..., None], np.where(good, np.sqrt(t / m["lim"]), 0.0)[..., None], -1)
        return out


CLASSIC = [Simple(), Count(), Reconstruct("pca"), Reconstruct("reg")]
