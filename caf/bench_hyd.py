"""Bench for the UCI hydraulic rig (plan 7.5), written before the tag freeze-2 from profile.txt and the definitions there; no sensor signal was
looked at. Same protocol as MmTepBench in caf/bench_fresh.py: the same outcome codes, cuts, placebo runs, fault menu and seeds.

World = one combination of cooler, accumulator and pump (36), numbered 0 to 35 in order of first appearance in cycle order.
Run   = a maximal piece of consecutive cycles of one world with at least 20 cycles, cut into consecutive runs of 50; a remainder under 20 cycles
        joins the run before it. Shorter pieces are not used. Window = one 60 s cycle, every sensor averaged to 1 Hz (H = 60).
Folds = six; world w is tested in fold (w + w // 12) % 6, so the three warm-up worlds 0, 12, 24 (the first world of each cooler block) fall
        in folds 0, 1, 2; the other 30 worlds learn. Signals are scaled by the runs of the 30 training worlds (mean and SD per sensor, every
        world the same weight). No boundary sensors, no analysers (period 1).
Faults: general menu (plan 7.3) on one sensor or a pair, to the run's end; horizon 8 cycles, drift ramp 8 cycles; two large faults per sensor
        and run, one small, one pair. Start = cycle 2, 8, 12, 18, 22 or 28 of the run, in turn over the runs in cycle order (only starts with
        start + 8 <= run length). In a run of four valve levels (steps at run cycles 1, 11, 21, 31) starts 2, 12, 22 keep the horizon inside one
        level (calm) and starts 8, 18, 28 put a valve step inside it (a real change; plan 7.3 rule 3). Logged per case as `when`: 0 calm, 1 change.
Runs are kept in one array padded to the longest run with the run's last sample; padded windows are never ok and carry no fault.
"""
from __future__ import annotations

import numpy as np

from caf.bench_fresh import MmPlant
from caf.data import faults, hydraulic

J, H = len(hydraulic.HYD["sensors"]), hydraulic.HYD["cycle_s"]            # 14 sensors, 60 samples per window at 1 Hz
SHORTEST, LONGEST, STARTS, LEFT = 20, 50, (2, 8, 12, 18, 22, 28), 8


def fold_of(w):
    """The fold that tests world w: every sixth world, shifted by one per cooler block of 12 worlds."""
    return (w + w // 12) % 6


def cut(a, b, lo=SHORTEST, hi=LONGEST):
    """Cycles [a, b) of one piece -> runs [(first, end)]: chunks of `hi`; a remainder under `lo` joins the chunk before; a piece under `lo`: none."""
    if b - a < lo:
        return []
    s = list(range(a, b, hi))
    if len(s) > 1 and b - s[-1] < lo:
        s.pop()
    return list(zip(s, s[1:] + [b]))


def pieces(world):
    """Maximal stretches of consecutive cycles with the same world: [(world, first, end)]."""
    e = np.flatnonzero(np.diff(world) != 0) + 1
    return [(int(world[a]), int(a), int(b)) for a, b in zip(np.r_[0, e], np.r_[e, len(world)])]


class HydPlant(MmPlant):
    """MmPlant whose sensors all report at every sample (plan 7.5), set rather than detected, and whose step SD counts the samples of a run
    only, not the padding after it."""

    def __init__(self, Z, world, ok, normal, live):
        super().__init__(Z, world, ok, H, J, normal, always=(), live=live)
        self.hold = np.tile([1, 0], (J, 1))
        d = np.diff(Z[normal][:, :, :J], axis=1)
        self.step = d[np.arange(d.shape[1])[None] < live[normal][:, None] * H - 1].std(0) + 1e-6
        self.calm = np.median(self._shape(Z[normal])[ok[normal]], 0)


class HydBench:
    """UCI hydraulic rig (plan 7.5). signals: (cycles, 60, 14) made-up data for code tests; None = caf.data.hydraulic.signals() (needs freeze-2)."""
    horizon, name, folds, MIN_LEFT = 8, "plant", range(6), LEFT

    def __init__(self, signals=None, reps=2, seed=0, kinds=("between", "floor", "shape")):
        self.reps, self.seed, self.kinds = reps, seed, kinds
        p, _ = hydraulic.profile()
        X = hydraulic.signals() if signals is None else np.asarray(signals, float)
        if X.shape != (len(p), H, J):
            raise ValueError(f"signals {X.shape}, expected {(len(p), H, J)}")
        self.combo = {}                                                     # (cooler, accumulator, pump) -> world
        for c in map(tuple, p[:, [0, 3, 2]].tolist()):
            self.combo.setdefault(c, len(self.combo))
        self.cycle_world = np.array([self.combo[c] for c in map(tuple, p[:, [0, 3, 2]].tolist())])
        self.ids = list(self.combo.values())
        runs = [(w, a, b) for w, s, e in pieces(self.cycle_world) for a, b in cut(s, e)]
        self.world = np.array([w for w, _, _ in runs])
        self.first = np.array([a for _, a, _ in runs])                     # first cycle of the run (0-based row of profile.txt)
        self.live = np.array([b - a for _, a, b in runs])                  # cycles in the run
        T = int(self.live.max())
        self.X = np.stack([np.pad(X[a:b].reshape(-1, J), ((0, (T - b + a) * H), (0, 0)), mode="edge") for _, a, b in runs])
        self.cond = p[:, :4]                                                # cooler, valve, pump, accumulator per cycle (labels only)
        can = [[s for s in STARTS if s + LEFT <= n] for n in self.live]    # starts that leave 8 cycles; 2, 8, 12 always do (runs >= 20)
        self.start = np.array([s[r % len(s)] for r, s in enumerate(can)])   # fault start (cycle of the run), in turn over the runs in cycle order
        self.change = self.changes(np.arange(len(self.live)), self.start)
        self.dropped = [w for w in self.ids if w not in set(self.world.tolist())]   # a world without a run of 20 cycles (none in profile.txt)
        self._p = {}

    def changes(self, r, h):
        """1 where the rig's labelled conditions change between the window before the fault and the end of its horizon (runs r, starts h)."""
        return np.array([int((self.cond[a + s - 1: a + s + self.horizon] != self.cond[a + s - 1]).any()) for a, s in zip(self.first[r], h)], int)

    def worlds(self, k):
        test = [w for w in self.ids if fold_of(w) == k]
        return [w for w in self.ids if w not in test and w not in self.dropped], [w for w in test if w not in self.dropped]

    def scale(self, train):
        """Mean and SD per sensor over the cycles of the training worlds' runs, every world the same weight."""
        x = [np.concatenate([self.X[r, : self.live[r] * H] for r in np.flatnonzero(self.world == w)]) for w in train]
        mu = np.mean([v.mean(0) for v in x], 0)
        sd = np.sqrt(np.mean([((v - mu) ** 2).mean(0) for v in x], 0))
        return mu, np.where(sd > 1e-6, sd, 1.0)

    def _fold(self, k):
        """The field object of fold k: all runs, standardised by the runs of the fold's training worlds only."""
        if k in self._p:
            return self._p[k]
        tr, _ = self.worlds(k)
        mu, sd = self.scale(tr)
        Z = (self.X - mu) / sd
        ok = np.arange(1, Z.shape[1] // H)[None] < self.live[:, None]
        P = HydPlant(Z, self.world, ok, np.isin(self.world, tr), self.live)
        P.run = np.arange(len(self.world))
        self._p = {k: P}                                                     # one fold in memory at a time
        return P

    def _k(self, train):
        return next(k for k in self.folds if set(self.worlds(k)[0]) == set(train))

    def field(self, train):
        return self._fold(self._k(train)).field(train, kinds=self.kinds)

    def _test_runs(self, k):
        P = self._fold(k)
        i = np.flatnonzero(np.isin(P.world, self.worlds(k)[1]))
        return P, i, self.start[i]

    def clean(self, k):
        P, i, _ = self._test_runs(k)
        return P.batch(i), P.world[i]

    def cases(self, k):
        P, i, h = self._test_runs(k)
        keep = np.flatnonzero(P.live[i] >= h + self.MIN_LEFT)
        g = np.random.default_rng([self.seed, 11, k])
        yield from self._make(P, i[keep], h[keep], keep, [("large", 1)] * self.reps + [("small", 1), ("large", 2)], range(J), g, faults.GENERAL,
                              self.change[i[keep]])

    def train_cases(self, k, worlds, names, per=48):
        """One large fault per sensor on up to `per` runs of the given worlds (training worlds of fold k only); start drawn from STARTS."""
        P = self._fold(k)
        g = np.random.default_rng([self.seed, 21, k])
        a = np.flatnonzero(np.isin(P.world, worlds) & np.isin(P.world, self.worlds(k)[0]))
        for j in range(J):
            i = np.sort(g.choice(a, min(per, len(a)), replace=False))
            h = np.array(STARTS)[g.integers(0, (np.array(STARTS)[None] + LEFT <= P.live[i][:, None]).sum(1))]   # STARTS is ascending
            for c in self._make(P, i, h, np.arange(len(i)), [("large", 1)], [j], g, names, self.changes(i, h)):
                yield P.world[i[c["run"]]], c

    def _make(self, P, i, h, keep, todo, sensors, g, menu, when):
        """As MmTepBench._make; the fault ends with the run (not in the padding). `faults` logs every drawn fault (dict with its seed);
        `when` is 1 where a labelled real change lies inside the horizon, else 0."""
        for size, m in todo:
            for j in sensors:
                js = np.stack([np.full(len(i), j)] + ([g.choice([x for x in range(J) if x != j], len(i))] if m == 2 else []), 1)
                Z, names, good, log = P.Z[i].copy(), [], np.ones(len(i), bool), []
                for r in range(len(i)):
                    nm, fs = [], []
                    for x in js[r]:
                        y, f = faults.held(P.Z[i[r], :, x], *P.hold[x], str(g.choice(menu)), g, size, h[r] * H, P.live[i[r]] * H, H, 8 * H, 4 * H)
                        nm.append("none" if f is None else f["name"]), fs.append(f)
                        if f is None:
                            good[r] = False
                        else:
                            Z[r, :, x] = y
                    names.append("+".join(nm)), log.append(fs)
                q = np.flatnonzero(good)
                bad = np.zeros((len(i), J), bool)
                np.put_along_axis(bad, js, True, 1)
                ch = {x: Z[q][:, :, x] for x in np.unique(js)}
                yield dict(batch=P.batch(i[q], ch), raw=Z[q], broken=bad[q], names=[names[x] for x in q], size=size, run=keep[q], start=h[q] - 1,
                           faults=[log[x] for x in q], when=when[q])
