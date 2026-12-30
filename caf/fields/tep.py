"""Plant field for the Tennessee Eastman runs: hourly level and spread of 52 variables, 41 sensors that can be blamed.

World = one process fault. Normal running is always in the fit and is not a world. Hours after a plant trip are dropped.
With the kind "copy" (R4-A, plan 5.13) every batch also carries own["copy"], as caf/fields/plant.py.
"""
from __future__ import annotations

import numpy as np

from caf.exp import study_tep as s
from caf.fields import plant
from caf.fields.linear import Linear

J, V, H, HOURS, EDGE = s.J, s.V, s.H, s.HOURS, s.EDGE
KINDS = ("between", "floor", "rise", "shape", "jump", "joint")


class Tep:
    """Raw development runs plus everything needed to turn (corrupted) samples into batches."""
    copy = False                                                            # R4-A (plan 5.13): set by field() when its kinds hold "copy"
    spread = True                                                           # E5 (plan 10): False = the between kind's level relations only

    def __init__(self):
        self.Z, self.f, self.r, self.live = s.load()
        n = (self.f == 0) & (self.r <= 40)
        N, self.ref = s.noise(self.Z[n])
        self.base = np.median(N[:, :, :J], (0, 1))
        self.hold = plant.periods(self.Z[n][:, :, :J])                      # 19 analysers update every 2nd or 5th sample
        self.step = plant.step_sd(self.Z[n][:, :, :J], self.hold[:, 0])
        self.calm = np.median(self.shape(self.Z[n]), (0, 1))
        self.calm_jump = np.median(self.jump(self.Z[n]), (0, 1))
        self.ok = np.arange(1, HOURS) < self.live[:, None]

    def shape(self, Z):
        return plant.shape(Z[:, :, :J], H, self.step, self.hold[:, 0])

    def jump(self, Z):
        return plant.jump(Z[:, :, :J], H, self.step, self.hold[:, 0])

    def batch(self, i, changed=None):
        """Runs i. changed: {sensor: (len(i), samples)} replaces that sensor's readings."""
        Z = self.Z[i]
        if changed:
            Z = Z.copy()
            for j, y in changed.items():
                Z[:, :, j] = y
        N, _ = s.noise(Z, self.ref)
        d = N[..., :J] - self.base
        own = {"floor": -d[..., None], "rise": d[..., None], "shape": self.shape(Z) - self.calm, "jump": self.jump(Z) - self.calm_jump}
        if self.copy:
            own["copy"] = plant.replayed(self, i, Z, J, H)
        return dict(A=s.rows(s.hourly(Z)), own=own, ok=self.ok[i], raw=np.where(np.arange(Z.shape[1])[None, :, None] < self.live[i][:, None, None] * H, Z, 0.0).astype(np.float32),
                    raw_n=self.live[i] * H)                                 # samples before the trip; the learned baselines neither learn from nor judge the rest

    def field(self, worlds, runs=range(1, 41), kinds=KINDS, npart=4, always=(0,)):
        self.copy = "copy" in kinds                                         # before any batch: every batch from now on carries own["copy"]
        data = {w: self.batch(np.flatnonzero((self.f == w) & np.isin(self.r, runs))) for w in sorted(set(worlds) | set(always))}
        copy = {w: [c, c] for w, c in ((w, self._copies(d)) for w, d in data.items())}
        n = 2 if self.spread else 1                                         # relation groups: 0 level, 1 spread
        target = [np.arange(J)[:, None]] * n
        cols = [np.stack([np.arange(J), V + np.arange(J)], 1)] * n
        may = np.ones(J, bool)
        may[EDGE] = False
        floor = {"floor": 0.05, "rise": 0.05, "shape": 0.05, "jump": 0.05} | ({"copy": 0.05} if self.copy else {})
        fd = Linear(data, J, target, cols, always, npart, kinds, {"between": may}, floor, copy, flat_kinds=("floor", "shape"))
        fd.spw, fd.skip, fd.raw_owner = H, 1, np.r_[np.arange(J), np.full(V - J, -1)]      # control variables belong to no sensor
        fd.act = (1, np.arange(J))                                          # R4-B: the hourly log spread of every sensor that can be blamed
        return fd

    @staticmethod
    def _copies(d):
        c = np.abs(np.corrcoef(d["A"][0][d["ok"]][:, :V].T)) > 0.999
        return np.tile(c[:J], (1, 2))
