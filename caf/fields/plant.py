"""Plant field for any machine sampled at a fixed step: the features of caf/fields/tep.py without its fixed sizes.

Z (N runs, T windows x H samples, V signals), standardised by normal running; the first J signals are sensors that can be blamed, the rest are
commands and set points. Per window: level, log spread; inside checks: noise floor, rising noise, single-sample outliers, ties at the extremes.
Copy (R4-A, plan 5.13; only with the kind "copy"): does a sensor play back its own past readings of the run (caf/fields/copycheck.py).
"""
from __future__ import annotations

import numpy as np

from caf.fields import copycheck
from caf.fields.linear import Linear

EPS = 0.05


def blocks(Z, H):
    return Z.reshape(len(Z), -1, H, *Z.shape[2:])


def level_spread(Z, H):
    w = blocks(Z, H)
    F = np.stack([w.mean(2), np.log(w.std(2) + EPS)], -1)
    A = np.concatenate([F[:, 1:], F[:, :-1]], 2)                            # this window, the window before, constant
    return np.moveaxis(np.concatenate([A, np.ones_like(A[:, :, :1])], 2), -1, 0)


def steps(Z, H):
    """Sample-to-sample steps per window; the first window is dropped."""
    return blocks(np.diff(Z, axis=1, prepend=Z[:, :1]), H)[:, 1:]


def periods(Z, longest=20):
    """(J, 2): period and phase of sensors that update only every p-th sample and hold their value in between (analysers); (1, 0) = every sample.
    Z (N, samples, J) healthy runs."""
    ch = (np.diff(Z, axis=1) != 0).mean(0)                                  # share of runs in which sample t + 1 differs from t
    out = np.tile([1, 0], (Z.shape[2], 1))
    for j in range(Z.shape[2]):
        t = np.flatnonzero(ch[:, j] > 0) + 1
        for p in range(longest, 1, -1):
            if len(t) and (t % p == t[0] % p).all():
                out[j] = p, t[0] % p
                break
    return out


def outlier(Z, per):
    """Distance of every reading to the median of itself and the readings before and after it (for a held sensor: its own last and next update)."""
    e = np.empty_like(Z)
    for p in np.unique(per):
        j = np.flatnonzero(per == p)
        q = np.concatenate([np.repeat(Z[:, :1, j], p, 1), Z[:, :, j], np.repeat(Z[:, -1:, j], p, 1)], 1)
        a, b, c = q[:, :-2 * p], q[:, p:-p], q[:, 2 * p:]
        e[:, :, j] = np.abs(b - np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c)))
    return e


def shape(Z, H, ref, per=None):
    """(N, samples, J) -> (N, T-1, J, 2) per window: largest single-reading outlier (log, in normal step SDs) and the share of samples tied at
    the window's highest or lowest value, less what one reading always gives (clipping)."""
    per = np.ones(Z.shape[2], int) if per is None else per
    e = blocks(outlier(Z, per), H)[:, 1:]
    z = blocks(Z, H)[:, 1:]
    tie = np.maximum((z == z.max(2, keepdims=True)).mean(2), (z == z.min(2, keepdims=True)).mean(2)) - per / H
    return np.stack([np.log(e.max(2) / ref + 0.05), tie], -1)


def jump(Z, H, ref, per=None):
    """(N, samples, J) -> (N, T-1, J, 1): largest step between two updates of a sensor in a window (log, in normal step SDs). An offset that
    starts at one reading and stays leaves one such step; the spike check of `shape` does not see it, because the median of three moves along."""
    per = np.ones(Z.shape[2], int) if per is None else per
    d = np.zeros_like(Z)
    for j, p in enumerate(per):
        d[:, p:, j] = np.abs(Z[:, p:, j] - Z[:, :-p, j])
    return np.log(blocks(d, H)[:, 1:].max(2) / ref + 0.05)[..., None]


def step_sd(Z, per):
    """SD of the step from one reading to the next, per sensor."""
    return np.array([(Z[:, p:, j] - Z[:, :-p, j]).std() for j, p in enumerate(per)]) + 1e-6


def replayed(P, i, Z, J, H):
    """R4-A (plan 5.13): copy evidence (N, T-1, J, 1) of the first J signals of runs i of P.Z, whose samples are now Z (after any change).
    Window t covers samples [(t + 1) H, (t + 2) H), as the other own features (the first window is dropped); the past is the run before it;
    window length H, k = 1 for H < 64 (copycheck.blocks); the other sensors of the same run synchronise. The search results and evidence of
    the stored runs are kept on P, so a case batch searches again only the readings it changed."""
    i = np.asarray(i).ravel()
    t = np.arange(1, Z.shape[1] // H) * H
    cache = P.__dict__.setdefault("_cp", {})
    new = [r for r in dict.fromkeys(i.tolist()) if r not in cache]
    for a in range(0, len(new), 64):
        rs = new[a:a + 64]
        Y = np.asarray(P.Z[rs][:, :, :J], float)
        st = copycheck.search(np.moveaxis(Y, 2, 1).reshape(-1, Y.shape[1], 1), H, t)
        st = {key: v.reshape(len(rs), J, -1) for key, v in st.items()}
        v = _sync(Y, st, H, t)
        for b, r in enumerate(rs):
            cache[r] = {key: st[key][b] for key in st}, v[b]
    out = np.stack([cache[r][1] for r in i])
    Y, Y0 = np.asarray(Z[:, :, :J], float), np.asarray(P.Z[i][:, :, :J], float)
    moved = ~((Y == Y0) | (np.isnan(Y) & np.isnan(Y0))).all(1)             # (N, J) readings that differ from the stored run
    rows = np.flatnonzero(moved.any(1))
    if len(rows):
        st = {key: np.stack([cache[r][0][key] for r in i[rows]]) for key in copycheck.KEYS}
        n, j = np.nonzero(moved[rows])
        s = copycheck.search(Y[rows[n], :, j][..., None], H, t)
        for key in st:
            st[key][n, j] = s[key]
        out[rows] = _sync(Y[rows], st, H, t)
    return out[..., None]


def _sync(Y, st, H, t):
    """Synchronised copy evidence (N, windows, J) of the J sensors of runs Y (N, samples, J), every sensor its own owner."""
    J = Y.shape[2]
    return copycheck.sync([Y[:, :, j:j + 1] for j in range(J)], np.arange(J), H, t, [{key: v[:, j] for key, v in st.items()} for j in range(J)])


class Plant:
    copy = False                                                            # R4-A: set by field() when its kinds hold "copy"
    spread = True                                                           # E5 (plan 10): False = the between kind's level relations only

    def __init__(self, Z, world, ok, H, J, normal, edge=(), always=(0,)):
        """ok (N, T-1): windows that may be used, from the second on. normal: mask of runs that set the usual noise. edge: boundary sensors."""
        self.Z, self.world, self.ok, self.H, self.J, self.V, self.always = Z, np.asarray(world), ok, H, J, Z.shape[2], tuple(always)
        self.may = np.ones(J, bool)
        self.may[list(edge)] = False
        use = ok[normal]
        d = steps(Z[normal], H)
        self.ref = d[use].reshape(-1, self.V).std(0) + 1e-6
        mid = lambda x: np.median(x[use], 0)                                # noqa: E731
        self.base = mid(self._noise(Z[normal]))
        self.hold = periods(Z[normal][:, :, :J])
        self.step = step_sd(Z[normal][:, :, :J], self.hold[:, 0])
        self.calm = mid(self._shape(Z[normal]))

    def _shape(self, Z):
        return shape(Z[:, :, : self.J], self.H, self.step, self.hold[:, 0])

    def _noise(self, Z):
        return np.log(steps(Z, self.H).std(2) / self.ref + 0.02)[..., : self.J]

    def batch(self, i, changed=None):
        """Runs i. changed: {sensor: (len(i), samples)} replaces that sensor's readings."""
        Z = self.Z[i]
        if changed:
            Z = Z.copy()
            for j, y in changed.items():
                Z[:, :, j] = y
        d = self._noise(Z) - self.base
        own = {"floor": -d[..., None], "rise": d[..., None], "shape": self._shape(Z) - self.calm}
        if self.copy:
            own["copy"] = replayed(self, i, Z, self.J, self.H)
        return dict(A=level_spread(Z, self.H), ok=self.ok[i], own=own)

    def field(self, worlds, runs=None, kinds=("between", "floor", "shape"), npart=4):
        """runs: mask of the runs that may be used for learning."""
        keep = np.ones(len(self.world), bool) if runs is None else runs
        J, V = self.J, self.V
        self.copy = "copy" in kinds                                         # before any batch: every batch from now on carries own["copy"]
        data = {w: self.batch(np.flatnonzero((self.world == w) & keep)) for w in sorted(set(worlds) | set(self.always))}
        copy = {}
        for w, d in data.items():
            with np.errstate(all="ignore"):
                c = np.abs(np.nan_to_num(np.corrcoef(d["A"][0][d["ok"]][:, :V].T))) > 0.999
            copy[w] = [np.tile(c[:J], (1, 2))] * 2
        n = 2 if self.spread else 1                                         # relation groups: 0 level, 1 spread
        cols = [np.stack([np.arange(J), V + np.arange(J)], 1)] * n
        floor = {"floor": 0.05, "rise": 0.05, "shape": 0.05} | ({"copy": 0.05} if self.copy else {})
        fd = Linear(data, J, [np.arange(J)[:, None]] * n, cols, self.always, npart, kinds, {"between": self.may},
                    floor, copy, flat_kinds=tuple(k for k in ("floor", "shape") if k in kinds))
        fd.act = (1, np.arange(J))                                          # R4-B: the hourly log spread of every sensor that can be blamed
        return fd


# ------------------------------------------------------------------------------------------------ LBNL air handler
def lbnl_days(x, on, H=60, first=0, hours=24):
    """Minutes -> days (N, hours x H, V) and ok (N, hours-1): hours in which the fan runs without a break, and so did the hour before."""
    n = (len(x) - first) // (hours * H)
    x, on = x[first: first + n * hours * H].reshape(n, hours * H, -1), on[first: first + n * hours * H].reshape(n, hours, H).all(2)
    return x, on[:, 1:] & on[:, :-1]
