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


def no_window(faults, live, train):
    """Faults none of whose first `train` runs lasts 2 h (live = hours before the trip; window h counts only if h < live)."""
    return [f for f, lv in zip(faults, live) if not (np.asarray(lv)[:train] >= 2).any()]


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
        # A fault that trips the plant within the first hour in every training run leaves no window to learn from or to judge
        # (window h counts only if h < live). It is no world at all; the folds stay every fifth fault of the full list (mode 4: fault 7).
        self.dropped = no_window(self.faults, self.live, self.TRAIN)
        self._p = {}

    def worlds(self, k):
        test = self.faults[k::5]
        return [f for f in self.faults if f not in test and f not in self.dropped], [f for f in test if f not in self.dropped]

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


class VtacBench:
    """VTaC (plan 7.4). World = patient record with a true alarm. The training and validation records give the fit and the limit (VOUCH: split
    in half, in a fixed random order); the official test records are the unseen worlds. One decision per true alarm, on the 16 s before it."""
    horizon, name, folds = 1, "icu", range(1)

    def __init__(self, seed=0, R=None):
        import pickle
        from pathlib import Path
        if R is None:                                                       # R: only for code tests on development data
            R = pickle.loads((Path(__file__).resolve().parents[1] / "data" / "proc" / "vtac" / "e1_cases.pkl").read_bytes())       # our own cache
        self.E = [r for r in R if r["true"]]
        recs = sorted({r["record"] for r in self.E})
        self.id = {r: i for i, r in enumerate(recs)}
        self.ev = {}
        for e in self.E:
            self.ev.setdefault(self.id[e["record"]], []).append(e)
        split = {self.id[e["record"]]: e["split"] for e in self.E}
        tr = np.array([w for w in sorted(self.ev) if split[w] in ("train", "val")])
        self.tr = [int(w) for w in np.random.default_rng([seed, 13]).permutation(tr)]
        self.te = [w for w in sorted(self.ev) if split[w] == "test"]

    @staticmethod
    def event(e, rel, ins, copy=None):
        """copy: the alarm window's copy evidence per channel (R4-A, caf/exp/icu_copy.py), None where the case file has none."""
        return dict(rel=rel, ins=ins, calm_rel=e["calm_rel"], calm_in=e["calm_in"]) | ({} if copy is None else {"copy": copy})

    def worlds(self, k):
        return list(self.tr), list(self.te)

    def field(self, train):
        from caf.fields.icu import Icu
        return Icu({w: [self.event(e, *e["clean"]["alarm"], e.get("copy", {}).get("alarm")) for e in self.ev[w]] for w in train})

    def clean(self, k):
        from caf.fields.icu import Icu
        ev, world = [], []
        for w in self.te:
            for e in self.ev[w]:
                ev.append(self.event(e, *e["clean"]["alarm"], e.get("copy", {}).get("alarm"))), world.append(w)
        return Icu.batch(ev), np.array(world)

    def train_cases(self, k, worlds, names):
        from caf.fields.icu import Icu
        for w in worlds:
            c = [(e, x) for e in self.ev[w] for x in e["cases"] if len(x["sensors"]) == 1 and x["size"] == "large" and x["names"][0] in names]
            if c:
                b = np.zeros((len(c), 4), bool)
                b[np.arange(len(c)), [x["sensors"][0] for _, x in c]] = True
                yield np.full(len(c), w), dict(batch=Icu.batch([self.event(e, x["rel"], x["ins"], x.get("copy")) for e, x in c]), broken=b, start=np.zeros(len(c), int))

    def cases(self, k):
        from caf.fields.icu import Icu
        ev, bad, names, size, run, n = [], [], [], [], [], 0
        for w in self.te:
            for e in self.ev[w]:
                for c in e["cases"]:
                    ev.append(self.event(e, c["rel"], c["ins"], c.get("copy")))
                    b = np.zeros(4, bool)
                    b[list(c["sensors"])] = True
                    bad.append(b), names.append("+".join(c["names"])), size.append(c["size"]), run.append(n)
                n += 1                                                          # index of this alarm among the clean runs
        size, names, run, bad = np.array(size), np.array(names), np.array(run), np.array(bad)
        for s in ("large", "small"):
            q = np.flatnonzero(size == s)
            yield dict(batch=Icu.batch([ev[a] for a in q]), broken=bad[q], names=list(names[q]), size=s, run=run[q], start=np.zeros(len(q), int))


# ------------------------------------------------------------------------------------------------ E2: real and author-made faults
def plant_cases(P, i, h, keep, todo, sensors, g, menu, J_, H_):
    """Added faults on plant-like runs, as MmTepBench._make (held sensors respected), for the supervised baseline's training cases."""
    n = P.Z.shape[1]
    for size, m in todo:
        for j in sensors:
            Z, names, good = P.Z[i].copy(), [], np.ones(len(i), bool)
            for r in range(len(i)):
                y, f = faults.held(P.Z[i[r], :, j], *P.hold[j], str(g.choice(menu)), g, size, h[r] * H_, n, H_, 8 * H_, 4 * H_)
                names.append("none" if f is None else f["name"])
                if f is None:
                    good[r] = False
                else:
                    Z[r, :, j] = y
            q = np.flatnonzero(good)
            bad = np.zeros((len(i), J_), bool)
            bad[:, j] = True
            yield dict(batch=P.batch(i[q], {j: Z[q][:, :, j]}), broken=bad[q], names=[names[x] for x in q], size=size, run=keep[q], start=h[q] - 1)


class HugadbBench:
    """HuGaDB v1 (plan 7.4, E2). World = person. Run = one recording, cut into 2.56 s windows (144 samples) and padded. Fit, scales and limit
    from the healthy recordings of the other people; tested on the person's own recordings: healthy, mixed (one to five gyroscopes listed as
    corrupted) and all six listed. Three bicycling files of person 01 with a stuck accelerometer are left out (plan 7.4).
    copy (VOUCH-3, plan 10, E2): own["copy"] and the kind "copy", the accelerometer and gyroscope of every unit against the recording's own
    past, as the wearable field does for a person's recording (caf/fields/imu.py, Imu._copies); set before field()."""
    horizon, name = 24, "wearables"
    copy = False
    DROP = {f"Data/HuGaDB_v1_bicycling_01_{k}.txt" for k in ("13", "17", "18")}

    def __init__(self, raw=False, seed=0):
        import re
        import zipfile
        from caf.data import fresh
        from caf.fields import imu
        self.imu, self.raw, self.seed = imu, raw, seed
        self.fs, self.full, self.M = fresh.HUGADB["fs"], fresh.HUGADB["full"], 6
        self.L = int(round(imu.SEC * self.fs))
        lab = fresh.hugadb_labels()
        names = sorted(n for n in zipfile.ZipFile(fresh.RAW / "hugadb" / "hugadb_v1.zip").namelist() if n.startswith("Data/HuGaDB_v1_") and n not in self.DROP)
        self.rec = {}
        for n in names:
            X, _ = fresh.hugadb(n)
            if len(X) < 3 * self.L:                                         # fewer than three windows: nothing to judge
                continue
            y = lab.get(n, np.zeros(6, np.int8))
            k = int((y == 1).sum())
            self.rec[n] = dict(X=X, person=int(re.search(r"_(\d\d)_\d\d\.txt", n)[1]), label=y, kind="healthy" if k == 0 else "all six" if k == 6 else "mixed")
            self.rec[n]["F"] = [self._unit(X[:, m], m) for m in range(self.M)]
        people = sorted({r["person"] for r in self.rec.values()})
        self.healthy = {p: [n for n, r in self.rec.items() if r["person"] == p and r["kind"] == "healthy"] for p in people}
        self.test = [p for p in people if any(r["person"] == p and r["kind"] == "mixed" for r in self.rec.values())]
        self.folds = range(len(self.test))
        self.reference([p for p in people if self.healthy[p]])

    def _unit(self, x, m):
        n = len(x) // self.L
        return self.imu.features(np.moveaxis(x[: n * self.L].reshape(n, self.L, 6), 1, 2).astype(float), self.fs, self.full)

    def reference(self, people):
        X = np.concatenate([self.rec[n]["X"] for p in people for n in self.healthy[p]])
        self.mu, self.sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-6

    def worlds(self, k):
        p = self.test[k]
        return [q for q, v in self.healthy.items() if v and q != p], [p]

    def batch(self, names, broken=None):
        """broken: per name {unit: [(cols, fault)]} as in ImuBench (faults in samples of the recording)."""
        F = []
        for j, n in enumerate(names):
            r, b = self.rec[n], (broken[j] if broken else {})
            if b:
                X = r["X"].copy()
                for m, fs_ in b.items():
                    for cols, f in fs_:
                        X[f["a"]:f["b"], m, cols] = faults.segment(r["X"][:, m, cols], f, self.mu[m, cols], self.sd[m, cols])
                F.append([self._unit(X[:, m], m) for m in range(self.M)])
            else:
                F.append(r["F"])
        T = max(len(u[0][0]) for u in F)
        N, M = len(names), self.M
        f, ins, ok = np.zeros((N, T, M, self.imu.NF)), np.full((N, T, M, 7), np.nan), np.zeros((N, T), bool)
        for j, u in enumerate(F):
            t = len(u[0][0])
            f[j, :t] = np.stack([a for a, _, _ in u], 1)
            ins[j, :t] = np.stack([b for _, b, _ in u], 1)
            ok[j, :t] = np.stack([c for _, _, c in u], 1).all(1)
        ok &= np.isfinite(f).all((-1, -2)) & np.isfinite(ins).all((-1, -2))
        A = np.concatenate([f.reshape(N, T, -1), np.ones((N, T, 1))], -1)
        d = dict(A=np.where(ok[..., None], A, 0.0)[None], own={"inside": np.where(ok[..., None, None], ins, np.nan)}, ok=ok)
        if self.copy:                                                       # finite everywhere, 0 where no match exists (as Imu.batch)
            if broken and any(broken):
                raise ValueError("HuGaDB copy numbers exist for the recordings as they are only (VOUCH never adds faults here)")
            cp = np.zeros((N, T, M, 2))
            for j, n in enumerate(names):
                c = self._copies(n)
                cp[j, :len(c)] = c
            d["own"]["copy"] = cp
        if self.raw:
            k = max(1, self.L // 32)
            S = self.L // k
            R = np.zeros((N, T * S, M * 6), np.float32)
            for j, n in enumerate(names):
                X = self.rec[n]["X"]
                if broken and broken[j]:
                    X = X.copy()
                    for m, fs_ in broken[j].items():
                        for cols, f in fs_:
                            X[f["a"]:f["b"], m, cols] = faults.segment(self.rec[n]["X"][:, m, cols], f, self.mu[m, cols], self.sd[m, cols])
                t = len(X) // self.L
                z = ((X[: t * self.L] - self.mu) / self.sd).reshape(t * S, k, M * 6).mean(1)
                R[j, : t * S] = np.nan_to_num(z)
            d["raw"], d["raw_n"] = R, np.array([len(self.rec[n]["X"]) // self.L * S for n in names])
        return d

    def _copies(self, n):
        """Copy evidence (windows, M, 2) of recording n, computed once per process (as Imu._copies, with the recording as the stream)."""
        from caf.fields import copycheck
        cache = self.__dict__.setdefault("_cp", {})
        if n not in cache:
            X = self.rec[n]["X"]
            S = [copycheck.ffill(X[:, m, c]) for m in range(self.M) for c in self.imu.GROUPS]
            t = np.arange(len(X) // self.L) * self.L
            st = [copycheck.search(x, self.L, t) for x in S]
            cache[n] = copycheck.evidence(S, np.repeat(np.arange(self.M), 2), self.L, t, st).reshape(len(t), self.M, 2)
        return cache[n]

    def field(self, train):
        from caf.fields.linear import Linear
        self.reference(train)
        data = {p: self.batch(self.healthy[p]) for p in train}
        idx = np.arange(self.M * self.imu.NF).reshape(self.M, self.imu.NF)
        kinds, floor, more = ("between", "inside", "joint"), {"between": 1e-6, "inside": 0.02}, {}
        if self.copy:                                                       # as Imu.field: a kind of its own, out of the joint relation
            kinds, floor["copy"], more["flat_kinds"] = kinds + ("copy",), 0.02, ("inside",)
        fd = Linear(data, self.M, [idx], [idx], (), 4, kinds, floor=floor, center=True, **more)
        k = max(1, self.L // 32)
        fd.spw, fd.skip, fd.raw_owner = self.L // k, 0, np.repeat(np.arange(self.M), 6)
        fd.res = self.imu.resolution(self.L)
        return fd

    def tests(self, k):
        """The recordings of the test person: (names, kind per name, label (N, 6) with 1 broken, 0 healthy, -1 not known)."""
        p = self.test[k]
        names = [n for n, r in self.rec.items() if r["person"] == p]
        return names, np.array([self.rec[n]["kind"] for n in names]), np.stack([self.rec[n]["label"] for n in names])

    def train_cases(self, k, worlds, names):
        """Added faults (for B7) on the training people's healthy recordings: one large fault on one unit from the third window to the end."""
        g = np.random.default_rng([self.seed, 22, k])
        for p in worlds:
            rs = [n for n in self.healthy[p] if len(self.rec[n]["X"]) >= 6 * self.L]
            for rep in range(2):
                br, bad, st, keep = [], np.zeros((len(rs), self.M), bool), [], []
                for j, n in enumerate(rs):
                    m, a, T = int(g.integers(self.M)), 2 * self.L, len(self.rec[n]["X"])
                    f = faults.draw(str(g.choice(names)), g, "large", a, T, T, self.fs, win=self.L, ramp=T - a, min_lag=T - a)
                    if f is not None:
                        br.append({m: [([slice(0, 3), slice(3, 6), slice(0, 6)][int(g.integers(3))], f)]}), keep.append(j), st.append(2)
                        bad[j, m] = True
                if keep:
                    yield np.full(len(keep), p), dict(batch=self.batch([rs[j] for j in keep], br), broken=bad[keep], start=np.array(st))


class LbnlBench:
    """LBNL single-duct air handler (plan 7.4, E2). Normal running (world 0) = the healthy year. Worlds 1 to 12 = equipment-fault cases (coil
    valve leaking, coil valve stuck, outdoor-air damper stuck; four each); a fold leaves one kind out. Run = one day, window = one hour, only
    hours in which the fan runs (and ran the hour before). The four supply-air temperature bias cases are scored by every fold's model. The
    four outdoor-air bias files are identical to each other and carry no bias (plan 7.4), so they are not used. kinds: the plant field's
    (VOUCH-3 adds "copy", plan 10, E2)."""
    horizon, name, H, J = 8, "plant", 60, 12
    kinds = ("between", "floor", "shape")
    KINDS = {"coi_leakage": ("010", "025", "040", "050"), "coi_stuck": ("010", "025", "050", "075"), "damper_stuck": ("010", "025", "075", "100")}
    BIAS = ("coi_bias_-4", "coi_bias_-2", "coi_bias_2", "coi_bias_4")

    def __init__(self, seed=0):
        from caf.data import fresh
        self.seed, self.folds = seed, range(3)
        cases = [("AHU", 0)] + [(f"{k}_{v}", 1 + 4 * a + b) for a, (k, vs) in enumerate(self.KINDS.items()) for b, v in enumerate(vs)] + [(n, 101 + b) for b, n in enumerate(self.BIAS)]
        Z, W, OK = [], [], []
        import zipfile
        files = zipfile.ZipFile(fresh.RAW / "lbnl" / "sdahu.zip").namelist()
        for name, w in cases:
            f = [n for n in files if n in (f"LBNL_FDD_Dataset_SDAHU/{name}_annual.csv", f"LBNL_FDD_Dataset_SDAHU/{name}_annual_short.csv")]
            assert len(f) == 1, (name, f)                                   # damper_stuck_100 is the short file of 214 days (plan 7.4)
            x, on, _ = fresh.lbnl(f[0])
            d, ok = plant.lbnl_days(x, on, self.H, fresh.LBNL["first"])
            Z.append(d.astype(np.float32)), OK.append(ok), W.append(np.full(len(d), w))
        Z, self.world, ok = np.concatenate(Z), np.concatenate(W), np.concatenate(OK)
        n = Z[self.world == 0].reshape(-1, Z.shape[2])
        on0 = np.concatenate([np.zeros((ok[self.world == 0].shape[0], 1), bool), ok[self.world == 0]], 1).repeat(self.H, 1).reshape(-1)
        mu, sd = n[on0].mean(0), n[on0].std(0)
        Z = ((Z - mu) / np.where(sd > 1e-6, sd, 1.0)).astype(np.float32)
        self.P = MmPlant(Z, self.world, ok, self.H, self.J, self.world == 0, live=np.full(len(Z), 24))
        self.P.run = np.zeros(len(Z), int)

    def worlds(self, k):
        test = list(range(1 + 4 * k, 5 + 4 * k))
        return [w for w in range(1, 13) if w not in test], test

    def field(self, train):
        return self.P.field(train, kinds=self.kinds)

    def tests(self, k):
        """(run indices, kind 'equip' or 'bias', world) of the held-out equipment cases and the four bias cases."""
        _, test = self.worlds(k)
        i = np.flatnonzero(np.isin(self.world, test) | (self.world > 100))
        return i, np.where(self.world[i] > 100, "bias", "equip"), self.world[i]

    def train_cases(self, k, worlds, names, per=48):
        g = np.random.default_rng([self.seed, 21, k])
        a = np.flatnonzero(np.isin(self.world, worlds) & (self.P.ok.sum(1) >= 12))
        for j in range(self.J):
            i = np.sort(g.choice(a, min(per, len(a)), replace=False))
            for c in plant_cases(self.P, i, g.integers(3, 13, len(i)), np.arange(len(i)), [("large", 1)], [j], g, names, self.J, self.H):
                yield self.world[i[c["run"]]], c


# ------------------------------------------------------------------------------------------------ round 2 (plan 7.5)
def _cat(bs):
    """Stack the batches of several people along the runs."""
    out = dict(A=np.concatenate([b["A"] for b in bs], 1), own={k: np.concatenate([b["own"][k] for b in bs]) for k in bs[0]["own"]},
               ok=np.concatenate([b["ok"] for b in bs]), raw=None if bs[0]["raw"] is None else np.concatenate([b["raw"] for b in bs]))
    return out


def fold_imu_bench(imu, nfold, reps=8, seed=0):
    """caf.bench.ImuBench with several test people per fold (Luo 2020: 10 folds of 3 people, person i of the id order in fold i mod 10).
    Same faults, starts and horizon; the test people's runs are stacked and every case's runs point into the stack (placebo pairs stay)."""
    from caf import bench

    class FoldImuBench(bench.ImuBench):
        def __init__(self):
            super().__init__(imu, reps, seed)
            self.folds = range(nfold)
            self.test = [self.people[k::nfold] for k in range(nfold)]

        def worlds(self, k):
            return [p for p in self.people if p not in self.test[k]], list(self.test[k])

        def clean(self, k):
            self.I.reference(self.worlds(k)[0])
            bs = [self.I.batch(p) for p in self.test[k]]
            return _cat(bs), np.concatenate([np.full(self.I.runs(p), p) for p in self.test[k]])

        def cases(self, k):
            g = np.random.default_rng([self.seed, 12, k])
            self.I.reference(self.worlds(k)[0])
            at = 0
            for p in self.test[k]:
                for c in self._make(p, g, [("large", 1)] * self.reps + [("small", 1), ("large", 2)], faults.IMU):
                    c["run"] = c["run"] + at
                    yield c
                at += self.I.runs(p)

    return FoldImuBench()
