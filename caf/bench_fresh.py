"""Benches for the fresh datasets, written after the freeze (tag freeze-1) by the definitions of plan 7.4. Same protocol as caf/bench.py:
the same outcome codes, cuts, placebo runs and tables. Nothing of the method (caf/core.py, caf/recipe.py) is changed here.
"""
from __future__ import annotations

import numpy as np

from caf.data import faults
from caf.fields import plant

EDGE = np.array([0, 1, 2, 3, 18, 20, 21])                                  # xmeas 1, 2, 3, 4, 19, 21, 22: as in TEP (plan 7.4)
J, H = 41, 20


class MmPlant(plant.Plant):
    """The general plant field plus what the learned baselines need (raw samples up to the trip). Its errors are those of plant.Plant."""

    def __init__(self, *a, live=None, **k):
        super().__init__(*a, **k)
        self.live = live

    def batch(self, i, changed=None):
        d = super().batch(i, changed)
        Z = self.Z[i] if not changed else self._with(i, changed)
        n = self.live[i] * self.H
        d["raw"] = np.where(np.arange(Z.shape[1])[None, :, None] < n[:, None, None], Z, 0.0).astype(np.float32)
        d["raw_n"] = n
        return d

    def _with(self, i, changed):
        Z = self.Z[i].copy()
        for j, y in changed.items():
            Z[:, :, j] = y
        return Z

    def field(self, *a, **k):
        fd = super().field(*a, **k)
        fd.spw, fd.skip, fd.raw_owner = self.H, 1, np.r_[np.arange(self.J), np.full(self.V - self.J, -1)]
        return fd


class MmTepBench:
    """Multi-mode TEP, one operating mode. World = process fault (28). Five folds over the faults in order, every fifth. The first 12 stored runs
    of a fault teach, the next 4 test. Normal running (world 0) = hours 5 to 29 of the training runs of the training faults. The 24 h after the
    process fault are cut into 1 h windows. Sensor faults start 4, 8 or 12 h after the process fault and stay, as in the TEP bench of E0."""
    horizon, name, MIN_LEFT, TRAIN = 8, "plant", 4, 12

    def __init__(self, mode, reps=2, seed=0, kinds=("between", "floor", "shape")):
        from caf.data import fresh
        self.mode, self.reps, self.seed, self.kinds = mode, reps, seed, kinds
        self.faults = list(fresh.MMTEP["faults"])
        self.folds = range(5)
        Z, N, L = [], [], []
        for k in self.faults:
            z, live, n = fresh.mmtep(mode, k)
            Z.append(z), N.append(n), L.append(live)
        self.post, self.pre, self.live = np.stack(Z), np.stack(N), np.stack(L)  # (28, 16, 480, 53), (28, 16, 480, 53), (28, 16)
        self.R = self.post.shape[1]
        self._p = {}

    def worlds(self, k):
        test = self.faults[k::5]
        return [f for f in self.faults if f not in test], test

    def _fold(self, k):
        """The field object of fold k: all runs, standardised by the normal running of the training faults' training runs only."""
        if k in self._p:
            return self._p[k]
        tr, _ = self.worlds(k)
        ti = [self.faults.index(f) for f in tr]
        ref = self.pre[ti, : self.TRAIN].reshape(-1, self.pre.shape[-1])
        mu, sd = ref.mean(0), ref.std(0)
        sd = np.where(sd > 1e-6, sd, 1.0)                                   # a signal constant in normal running stays as it is, centred
        F, R = len(self.faults), self.R
        Z = np.concatenate([self.pre[ti, : self.TRAIN].reshape(-1, *self.pre.shape[2:]), self.post.reshape(-1, *self.post.shape[2:])])
        Z = (Z - mu) / sd
        n0 = len(ti) * self.TRAIN
        world = np.r_[np.zeros(n0, int), np.repeat(self.faults, R)]
        run = np.r_[np.tile(np.arange(self.TRAIN), len(ti)), np.tile(np.arange(R), F)]
        live = np.r_[np.full(n0, 24), self.live.reshape(-1)]
        ok = np.arange(1, 24)[None] < live[:, None]
        P = MmPlant(Z, world, ok, H, J, world == 0, edge=EDGE, live=live)
        P.run = run
        self._p = {k: P}                                                     # one fold in memory at a time
        return P

    def _k(self, train):
        return next(k for k in self.folds if set(self.worlds(k)[0]) == set(train))

    def field(self, train):
        P = self._fold(self._k(train))
        return P.field(train, runs=(P.run < self.TRAIN), kinds=self.kinds)

    def _test_runs(self, k):
        P = self._fold(k)
        _, test = self.worlds(k)
        i = np.flatnonzero(np.isin(P.world, test) & (P.run >= self.TRAIN))
        return P, i, np.array([4, 8, 12])[P.run[i] % 3]

    def clean(self, k):
        P, i, _ = self._test_runs(k)
        return P.batch(i), P.world[i]

    def cases(self, k):
        P, i, h = self._test_runs(k)
        keep = np.flatnonzero(P.live[i] >= h + self.MIN_LEFT)
        g = np.random.default_rng([self.seed, 11, self.mode, k])
        yield from self._make(P, i[keep], h[keep], keep, [("large", 1)] * self.reps + [("small", 1), ("large", 2)], range(J), g, faults.GENERAL)

    def train_cases(self, k, worlds, names, per=48):
        P = self._fold(k)
        g = np.random.default_rng([self.seed, 21, self.mode, k])
        a = np.flatnonzero((P.run < self.TRAIN) & np.isin(P.world, worlds) & (P.live >= 16))
        for j in range(J):
            i = np.sort(g.choice(a, min(per, len(a)), replace=False))
            for c in self._make(P, i, g.integers(3, 13, len(i)), np.arange(len(i)), [("large", 1)], [j], g, names):
                yield P.world[i[c["run"]]], c

    def _make(self, P, i, h, keep, todo, sensors, g, menu):
        n = P.Z.shape[1]
        for size, m in todo:
            for j in sensors:
                js = np.stack([np.full(len(i), j)] + ([g.choice([x for x in range(J) if x != j], len(i))] if m == 2 else []), 1)
                Z, names, good = P.Z[i].copy(), [], np.ones(len(i), bool)
                for r in range(len(i)):
                    nm = []
                    for x in js[r]:
                        y, f = faults.held(P.Z[i[r], :, x], *P.hold[x], str(g.choice(menu)), g, size, h[r] * H, n, H, 8 * H, 4 * H)
                        nm.append("none" if f is None else f["name"])
                        if f is None:
                            good[r] = False
                        else:
                            Z[r, :, x] = y
                    names.append("+".join(nm))
                q = np.flatnonzero(good)
                bad = np.zeros((len(i), J), bool)
                np.put_along_axis(bad, js, True, 1)
                ch = {x: Z[q][:, :, x] for x in np.unique(js)}
                yield dict(batch=P.batch(i[q], ch), raw=Z[q], broken=bad[q], names=[names[x] for x in q], size=size, run=keep[q], start=h[q] - 1)
