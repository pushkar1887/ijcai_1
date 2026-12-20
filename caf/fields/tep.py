"""Plant field for the Tennessee Eastman runs: hourly level and spread of 52 variables, 41 sensors that can be blamed.

World = one process fault. Normal running is always in the fit and is not a world. Hours after a plant trip are dropped.
"""
from __future__ import annotations

import numpy as np

from caf.exp import study_tep as s
from caf.fields.linear import Linear

J, V, H, HOURS, EDGE = s.J, s.V, s.H, s.HOURS, s.EDGE
KINDS = ("between", "floor", "rise", "shape", "joint")


def shape(Z, ref):
    """(N, samples, J) -> (N, HOURS-1, J, 2) per hour: largest single-sample outlier (distance to the median of three neighbours, log,
    in normal step SDs) and the share of samples tied at the hour's highest or lowest value (clipping; one sample is always there)."""
    p = np.concatenate([Z[:, :1], Z, Z[:, -1:]], 1)
    a, b, c = p[:, :-2], p[:, 1:-1], p[:, 2:]
    e = np.abs(b - np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c)))
    w = lambda x: x.reshape(len(x), HOURS, H, -1)[:, 1:]                    # noqa: E731
    z = w(Z)
    tie = np.maximum((z == z.max(2, keepdims=True)).mean(2), (z == z.min(2, keepdims=True)).mean(2)) - 1 / H
    return np.stack([np.log(w(e).max(2) / ref + 0.05), tie], -1)


class Tep:
    """Raw development runs plus everything needed to turn (corrupted) samples into batches."""

    def __init__(self):
        self.Z, self.f, self.r, self.live = s.load()
        n = (self.f == 0) & (self.r <= 40)
        N, self.ref = s.noise(self.Z[n])
        self.base = np.median(N[:, :, :J], (0, 1))
        self.calm = np.median(shape(self.Z[n][:, :, :J], self.ref[:J]), (0, 1))
        self.ok = np.arange(1, HOURS) < self.live[:, None]

    def batch(self, i, changed=None):
        """Runs i. changed: {sensor: (len(i), samples)} replaces that sensor's readings."""
        Z = self.Z[i]
        if changed:
            Z = Z.copy()
            for j, y in changed.items():
                Z[:, :, j] = y
        N, _ = s.noise(Z, self.ref)
        d = N[..., :J] - self.base
        return dict(A=s.rows(s.hourly(Z)), own={"floor": -d[..., None], "rise": d[..., None], "shape": shape(Z[:, :, :J], self.ref[:J]) - self.calm}, ok=self.ok[i], raw=np.where(np.arange(Z.shape[1])[None, :, None] < self.live[i][:, None, None] * H, Z, 0.0).astype(np.float32))

    def field(self, worlds, runs=range(1, 41), kinds=KINDS, npart=4, always=(0,)):
        data = {w: self.batch(np.flatnonzero((self.f == w) & np.isin(self.r, runs))) for w in sorted(set(worlds) | set(always))}
        copy = {w: [c, c] for w, c in ((w, self._copies(d)) for w, d in data.items())}
        target = [np.arange(J)[:, None]] * 2
        cols = [np.stack([np.arange(J), V + np.arange(J)], 1)] * 2
        may = np.ones(J, bool)
        may[EDGE] = False
        fd = Linear(data, J, target, cols, always, npart, kinds, {"between": may}, {"floor": 0.05, "rise": 0.05, "shape": 0.05}, copy, flat_kinds=("floor", "shape"))
        fd.spw, fd.skip, fd.raw_owner = H, 1, np.r_[np.arange(J), np.full(V - J, -1)]      # control variables belong to no sensor
        return fd

    @staticmethod
    def _copies(d):
        c = np.abs(np.corrcoef(d["A"][0][d["ok"]][:, :V].T)) > 0.999
        return np.tile(c[:J], (1, 2))
