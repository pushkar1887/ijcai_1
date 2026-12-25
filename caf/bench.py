"""One protocol for every method (plan 9): the same runs, faults, placebo runs and cuts. Used by E0 and, after the freeze, by E1.

A bench offers   folds, worlds(fold) -> (train, test), field(train), clean(fold) -> batch + world per run, cases(fold) -> case batches.
A case batch is  dict(batch, broken (N, M) bool, names, size, run (index into the clean runs), start (first window of the fault)).
"""
from __future__ import annotations

import numpy as np

from caf import core
from caf.data import faults

ALPHAS = (0.05, 0.10, 0.125, 0.20)


# ------------------------------------------------------------------------------------------------ outcomes
def outcome(S, cut, broken, start, horizon):
    """0 nobody, 1 only broken sensors but not all, 2 exactly the broken ones, 3 a healthy one among them; decided at the first blame."""
    i, nm = core.first_blame(S, cut, start, horizon)
    bad, hit = (nm & ~broken).any(1), (nm & broken).any(1)
    return np.where(i < 0, 0, np.where(bad, 3, np.where(hit & (nm == broken).all(1), 2, 1))).astype(np.int8), i


class Method:
    """Wraps a plain method (fit, score): left-out peaks for the world-wise limit, one fit on all worlds for new runs."""

    def __init__(self, base, fd, worlds, groups=None, wait=0):
        self.base, self.fd, self.wait, W = base, fd, wait, list(worlds)
        self.one = base.fit(fd, W)
        self.peaks = []
        for g in (groups or [[w] for w in W]):
            m = base.fit(fd, [w for w in W if w not in g])
            self.peaks += [self._s(m, fd.data[w]).max((1, 2)) for w in g]

    def _s(self, m, b):
        s = self.base.score(self.fd, m, b)
        if "ok" in b:                                                       # windows nobody may judge (plant after a trip, missing IMU) count for no method
            s = np.where(b["ok"][..., None], s, 0.0)
        return core.hold(s, self.wait)

    def scores(self, b):
        return {"one": self._s(self.one, b)}

    def cut(self, a, use="one"):
        return core.limit(self.peaks, a)


def faulty_windows(bench, k, worlds, names):
    """Broken training windows for the supervised baseline: {world: (features (n, P), index of the broken sensor (n,))}."""
    out = {w: ([], []) for w in worlds}
    fd = None
    for w, c in bench.train_cases(k, worlds, names):
        fd = fd or bench.field(worlds)
        x = fd.flat(c["batch"])
        t = np.arange(x.shape[1])[None]
        on = (t >= c["start"][:, None]) & (t < (c["start"] + bench.horizon)[:, None]) & np.isfinite(x).any(-1)
        y = np.broadcast_to(c["broken"].argmax(1)[:, None], on.shape)
        for v in np.unique(w):
            q = on & (w == v)[:, None]
            out[v][0].append(x[q]), out[v][1].append(y[q])
    return {w: (np.concatenate(a), np.concatenate(b)) if a else (np.zeros((0, 1)), np.zeros(0)) for w, (a, b) in out.items()}


class VouchMethod:
    def __init__(self, fd, worlds, opt, split=False, uses=("one", "all", "plus")):
        self.v, self.uses = core.Vouch(fd, worlds, opt, split), (("one",) if split else uses)
        self.peaks = self.v.peaks

    def scores(self, b):
        return self.v.scores(b, self.uses)

    def cut(self, a, use):
        return self.v.cut(a, use)


def cut_grid(m, use):
    """Cuts for the curve: the promised ones first, then a range of healthy peaks."""
    if use == "plus":
        g = list(-np.linspace(0.02, 0.6, 24))
    else:
        p = np.concatenate(m.peaks)
        g = list(np.quantile(p, np.linspace(.2, 1, 18))) + [p.max() * x for x in (1.1, 1.25, 1.5, 2, 3, 5)]
    return np.array([m.cut(a, use) for a in ALPHAS] + g)


def run(bench, fold, methods):
    """methods: {name: object with scores(batch), cut(alpha, use), peaks}. Returns arrays for `table`."""
    cb, world, hz = *bench.clean(fold), bench.horizon
    uses = {(n, u): cut_grid(m, u) for n, m in methods.items() for u in getattr(m, "uses", ("one",))}
    clean = {n: m.scores(cb) for n, m in methods.items()}
    out = dict(world=world, meta=[], fam=[], code={k: [] for k in uses}, null={k: [] for k in uses}, delay={k: [] for k in uses}, cuts=uses)
    out["false"] = {(n, u): (clean[n][u].max((1, 2))[None] > c[:, None]) for (n, u), c in uses.items()}
    for c in bench.cases(fold):
        S = {n: m.scores(c["batch"]) for n, m in methods.items()}
        N = len(c["broken"])
        out["meta"].append(np.stack([world[c["run"]], c["run"], np.full(N, c["size"] == "large"), c["broken"].sum(1), np.asarray(c.get("when", np.zeros(N)))], 1).astype(np.int32))
        out["fam"] += list(c["names"])
        for (n, u), cs in uses.items():
            r = [outcome(S[n][u], x, c["broken"], c["start"], hz) for x in cs]
            z = [outcome(clean[n][u][c["run"]], x, c["broken"], c["start"], hz)[0] for x in cs]
            out["code"][n, u].append(np.stack([a for a, _ in r]))
            out["delay"][n, u].append(np.stack([np.where(i >= 0, i - c["start"], -1) for _, i in r]).astype(np.int16))
            out["null"][n, u].append(np.stack(z))
    out["meta"], out["fam"] = np.concatenate(out["meta"]), np.array(out["fam"])
    for k in ("code", "null", "delay"):
        out[k] = {q: np.concatenate(v, 1) for q, v in out[k].items()}
    return out


# ------------------------------------------------------------------------------------------------ tables
def stack(R):
    """Join folds; worlds stay distinct."""
    o = dict(world=np.concatenate([r["world"] for r in R]), meta=np.concatenate([r["meta"] for r in R]), fam=np.concatenate([r["fam"] for r in R]))
    for k in ("code", "null", "delay", "false"):
        o[k] = {q: np.concatenate([r[k][q] for r in R], 1) for q in R[0][k]}
    return o


def by_world(x, w):
    u = np.unique(w)
    return u, np.array([x[w == v].mean() for v in u])


def select(o, size=1, n=1, drop=("stuck",), only=None, when=None):
    s = (o["meta"][:, 2] == size) & (o["meta"][:, 3] == n)
    if drop:
        s &= ~np.isin(o["fam"], drop)
    if only:
        s &= np.isin(o["fam"], only)
    return s if when is None else s & (o["meta"][:, 4] == when)


def net(o, q, i, s):
    """Net right per world at cut i: share with only broken sensors named, minus the same without the fault."""
    good = lambda c: ((c == 1) | (c == 2)).astype(float)                    # noqa: E731
    return by_world(good(o["code"][q][i, s]) - good(o["null"][q][i, s]), o["meta"][s, 0])


def curve(o, q, s, at=(0.05, 0.10, 0.125, 0.20)):
    """Net right at a measured false blame, interpolated over the cuts (best net right reachable at or below that rate)."""
    fb = np.array([by_world(f.astype(float), o["world"])[1].mean() for f in o["false"][q]])
    nt = np.array([net(o, q, i, s)[1].mean() for i in range(len(fb))])
    k = np.argsort(fb, kind="stable")
    fb, nt = np.r_[0.0, fb[k]], np.r_[0.0, nt[k]]
    nt = np.maximum.accumulate(nt)
    x, j = np.unique(fb, return_index=True)
    y = np.array([nt[fb == v].max() for v in x])
    return [float(np.interp(a, x, y)) for a in at]


def ci(v, B=10000, seed=0):
    v = np.asarray(v, float)
    b = v[np.random.default_rng(seed).integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


# ------------------------------------------------------------------------------------------------ plant
class TepBench:
    """Rieth TEP: 20 process faults, 5 folds, every fault unseen once. Faults start 4, 8 or 12 h after the process fault and stay."""
    horizon, name = 8, "plant"

    def __init__(self, reps=4, kinds=("between", "floor", "rise", "shape", "jump", "joint"), seed=0):
        from caf.exp import study_tep as s
        from caf.fields.tep import Tep
        self.s, self.T, self.reps, self.kinds, self.folds, self.seed = s, Tep(), reps, kinds, range(5), seed

    def worlds(self, k):
        return [w for w in range(1, 21) if w not in self.s.FOLDS[k]], list(self.s.FOLDS[k])

    def field(self, train):
        return self.T.field(train, kinds=self.kinds)

    def _runs(self, k):
        T = self.T
        i = np.flatnonzero((T.r > 40) & np.isin(T.f, self.s.FOLDS[k]))
        return i, np.array([4, 8, 12])[(T.r[i] - 41) % 3]

    def clean(self, k):
        i, _ = self._runs(k)
        return self.T.batch(i), self.T.f[i]

    def raw(self, i, changed):
        Z = self.T.Z[i].copy()
        for j, y in changed.items():
            Z[:, :, j] = y
        return Z

    def train_cases(self, k, worlds, names, per=48):
        T, s, g = self.T, self.s, np.random.default_rng([self.seed, 21, k])
        a = np.flatnonzero((T.r <= 40) & np.isin(T.f, worlds) & (T.live >= 16))
        for j in range(s.J):
            i = np.sort(g.choice(a, per, replace=False))
            for c in self._make(i, g.integers(3, 13, per), np.arange(per), [("large", 1)], [j], g, names):
                yield T.f[i[c["run"]]], c

    def cases(self, k):
        T, s = self.T, self.s
        i, h = self._runs(k)
        keep = np.flatnonzero(T.live[i] >= h + s.MIN_LEFT)
        g = np.random.default_rng([self.seed, 11, k])
        yield from self._make(i[keep], h[keep], keep, [("large", 1)] * self.reps + [("small", 1), ("large", 2)], range(s.J), g, faults.GENERAL)

    def _make(self, i, h, keep, todo, sensors, g, menu):
        T, s = self.T, self.s
        n = T.Z.shape[1]
        for size, m in todo:
            for j in sensors:
                js = np.stack([np.full(len(i), j)] + ([g.choice([x for x in range(s.J) if x != j], len(i))] if m == 2 else []), 1)
                Z, names, good = T.Z[i].copy(), [], np.ones(len(i), bool)
                for r in range(len(i)):
                    nm = []
                    for x in js[r]:
                        y, f = faults.held(T.Z[i[r], :, x], *T.hold[x], str(g.choice(menu)), g, size, h[r] * s.H, n, s.H, 8 * s.H, 4 * s.H)
                        nm.append("none" if f is None else f["name"])
                        if f is None:
                            good[r] = False
                        else:
                            Z[r, :, x] = y
                    names.append("+".join(nm))
                q = np.flatnonzero(good)
                bad = np.zeros((len(i), s.J), bool)
                np.put_along_axis(bad, js, True, 1)
                ch = {x: Z[q][:, :, x] for x in np.unique(js)}
                yield dict(batch=T.batch(i[q], ch), raw=Z[q], broken=bad[q], names=[names[x] for x in q], size=size, run=keep[q], start=h[q] - 1)


# ------------------------------------------------------------------------------------------------ wearables
class ImuBench:
    """Leave one person out. Faults start 31 to 51 s into a two-minute run and last 60 s, on the accelerometer, the gyroscope or both."""
    horizon, name = 24, "wearables"

    def __init__(self, imu, reps=6, seed=0):
        self.I, self.reps, self.people, self.seed = imu, reps, list(imu.X), seed
        self.folds = range(len(self.people))

    def worlds(self, k):
        return [p for p in self.people if p != self.people[k]], [self.people[k]]

    def field(self, train):
        self.I.reference(train)
        return self.I.field(train)

    def clean(self, k):
        p = self.people[k]
        self.I.reference(self.worlds(k)[0])
        b = self.I.batch(p)
        return b, np.full(self.I.runs(p), p)

    def train_cases(self, k, worlds, names):
        g = np.random.default_rng([self.seed, 22, k])
        self.I.reference(self.worlds(k)[0])
        for p in worlds:
            for c in self._make(p, g, [("large", 1)] * 4, names):
                yield np.full(len(c["run"]), p), c

    def cases(self, k):
        g = np.random.default_rng([self.seed, 12, k])
        self.I.reference(self.worlds(k)[0])
        yield from self._make(self.people[k], g, [("large", 1)] * self.reps + [("small", 1), ("large", 2)], faults.IMU)

    def _make(self, p, g, todo, menu):
        from caf.fields.imu import BLOCK
        I = self.I
        L, n = I.L, I.runs(p)
        dur = int(60 * I.fs)
        for size, m in todo:
            for c in range(I.M):
                br, names, st, good, bad = [], [], [], [], np.zeros((n, I.M), bool)
                for r in range(n):
                    w0 = int(g.integers(12, 21))
                    a = (r * BLOCK + w0) * L
                    js = [c] + ([int(g.choice([x for x in range(I.M) if x != c]))] if m == 2 else [])
                    d, nm = {}, []
                    for j in js:
                        f0 = faults.draw(str(g.choice(menu)), g, size, a, a + dur, len(I.X[p]), I.fs, win=L, ramp=dur, min_lag=dur)
                        cols = [slice(0, 3), slice(3, 6), slice(0, 6)][int(g.integers(3))]
                        nm.append("none" if f0 is None else f0["name"])
                        if f0 is not None:
                            d[j] = [(cols, f0)]
                    bad[r, js] = True
                    good.append("none" not in nm)
                    br.append(d), names.append("+".join(nm)), st.append(w0)
                q = np.flatnonzero(good)
                yield dict(batch=I.batch(p, q, [br[x] for x in q]), broken=bad[q], names=[names[x] for x in q], size=size, run=q, start=np.array(st)[q], faults=[br[x] for x in q])


# ------------------------------------------------------------------------------------------------ ICU
class IcuBench:
    """CinC 2015: worlds are the records with a true alarm, five folds. One decision per alarm. Clean runs: the alarm itself."""
    horizon, name = 1, "icu"

    def __init__(self, R, seed=0):
        self.R, self.T = R, np.array([i for i, r in enumerate(R) if r["true"]])
        self.fold = np.random.default_rng([seed, 13]).permutation(len(self.T)) % 5
        self.folds = range(5)

    @staticmethod
    def event(r, rel, ins, copy=None):
        """copy: the alarm window's copy evidence per channel (R4-A, caf/exp/icu_copy.py), None where the case file has none."""
        return dict(rel=rel, ins=ins, calm_rel=r["calm_rel"], calm_in=r["calm_in"]) | ({} if copy is None else {"copy": copy})

    def worlds(self, k):
        return [int(v) for v in np.random.default_rng([k, 14]).permutation(self.T[self.fold != k])], [int(v) for v in self.T[self.fold == k]]

    def field(self, train):
        from caf.fields.icu import Icu
        return Icu({i: [self.event(self.R[i], *self.R[i]["clean"]["alarm"], self.R[i].get("copy", {}).get("alarm"))] for i in train})

    def clean(self, k):
        from caf.fields.icu import Icu
        t = self.worlds(k)[1]
        ev = [self.event(self.R[i], *self.R[i]["clean"][w], self.R[i].get("copy", {}).get(w)) for w in ("alarm", "calm") for i in t]
        return Icu.batch(ev[: len(t)]), np.array(t)

    def train_cases(self, k, worlds, names):
        from caf.fields.icu import Icu
        for i in worlds:
            c = [c for c in self.R[i]["cases"] if len(c["sensors"]) == 1 and c["size"] == "large" and c["names"][0] in names]
            if c:
                b = np.zeros((len(c), 4), bool)
                b[np.arange(len(c)), [x["sensors"][0] for x in c]] = True
                yield np.full(len(c), i), dict(batch=Icu.batch([self.event(self.R[i], x["rel"], x["ins"], x.get("copy")) for x in c]), broken=b, start=np.zeros(len(c), int))

    def cases(self, k):
        from caf.fields.icu import Icu
        t = self.worlds(k)[1]
        ev, bad, names, size, run = [], [], [], [], []
        for x, i in enumerate(t):
            for c in self.R[i]["cases"]:
                if c["when"] != "alarm":
                    continue
                ev.append(self.event(self.R[i], c["rel"], c["ins"], c.get("copy")))
                b = np.zeros(4, bool)
                b[list(c["sensors"])] = True
                bad.append(b), names.append("+".join(c["names"])), size.append(c["size"]), run.append(x)
        size, names, run, bad = np.array(size), np.array(names), np.array(run), np.array(bad)
        for s in ("large", "small"):
            q = np.flatnonzero(size == s)
            yield dict(batch=Icu.batch([ev[a] for a in q]), broken=bad[q], names=list(names[q]), size=s, run=run[q], start=np.zeros(len(q), int))
