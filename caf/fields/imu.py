"""Wearables: several IMUs on one person. World = person, run = two minutes of the recording, base window = 2.56 s.

Between: mean acceleration per axis and log motion energy (acceleration, rotation) of one IMU from the other IMUs.
Inside, per IMU: gravity has length g; gravity turns the way the gyroscope says; the noise floor cannot drop; samples stuck at the
window's extremes; spikes; readings outside the device's range; roughness (white noise on a smooth movement).
Copy (R4-A, plan 5.13; only with Imu.copy): does the accelerometer or the gyroscope play back its own past (caf/fields/copycheck.py).
"""
from __future__ import annotations

import numpy as np

from caf.data import faults
from caf.fields import copycheck
from caf.fields.linear import Linear

G0, CHECKS = 9.81, ("gravity", "turn", "quiet", "flat_top", "spike", "range", "rough")
SEC, BLOCK, NF = 2.56, 48, 5                                                # window (s), windows per run, between features per IMU
GROUPS = (slice(0, 3), slice(3, 6))                                         # the copy check's signals: accelerometer, gyroscope


def features(W, fs, full):
    """W (n, 6, L): acceleration (m/s2), rotation (rad/s) of one IMU. full: (acc, gyro) range. -> between (n, 5), inside (n, 7), ok (n,)."""
    miss = np.isnan(W).any(1).mean(-1)
    W = np.nan_to_num(W)
    a, w = W[:, :3], W[:, 3:]
    na, nw = np.sqrt((a ** 2).sum(1)), np.sqrt((w ** 2).sum(1))
    f = np.concatenate([a.mean(-1), np.log(na.std(-1) + 0.05)[:, None], np.log(np.sqrt((w ** 2).sum(1).mean(-1)) + 0.02)[:, None]], 1)
    k, d = max(3, int(round(.25 * fs))), max(1, int(round(.1 * fs)))

    def mov(x):
        c = np.cumsum(np.concatenate([np.zeros(x.shape[:-1] + (1,)), x], -1), -1)
        return (c[..., k:] - c[..., :-k]) / k
    al, wl = mov(a), mov(w)
    da, h = (al[..., d:] - al[..., :-d]) * fs / d, d // 2
    n = da.shape[-1]
    turn = np.cross(wl[..., h:h + n], al[..., h:h + n], axis=1)
    rms = lambda x: np.sqrt((x ** 2).sum(1).mean(-1))                       # noqa: E731
    d1, d2 = np.diff(W, axis=-1), np.diff(W, 2, axis=-1)
    s2 = d2.std(-1)
    ad = np.abs(d2)
    rail = np.maximum((W == W.max(-1, keepdims=True)).mean(-1), (W == W.min(-1, keepdims=True)).mean(-1)).max(1)
    lim = np.array([full[0]] * 3 + [full[1]] * 3)[None, :, None]
    ins = np.stack([np.abs(np.sqrt((a.mean(-1) ** 2).sum(1)) - G0) / (0.1 * G0 + na.std(-1)), rms(da + turn) / (rms(da) + rms(turn) + 0.5),
                    -np.log10(s2.min(1) + 1e-6), rail, (ad.max(-1) / (np.median(ad, -1) + 1e-2)).max(1) ** .5,
                    (np.abs(W) >= 0.98 * lim).mean(-1).max(1) * 10, np.log(s2 / (d1.std(-1) + 1e-3) + 0.05).max(1)], 1)
    return f, ins, miss <= 0.2


def resolution(L):
    """Smallest step of each inside check for a window of L samples: the two shares of samples (at the window's extremes, at the device's
    range, the latter times 10) move by one sample at a time; the others are continuous (0 = not known)."""
    res = np.zeros(len(CHECKS))
    res[CHECKS.index("flat_top")], res[CHECKS.index("range")] = 1 / L, 10 / L
    return {"inside": res}


class Imu:
    """People's raw streams X[p] = (T, M, 6) in m/s2 and rad/s."""
    copy = False                                                            # R4-A (plan 5.13): own["copy"] and the kind "copy"; set before field()

    def __init__(self, X, fs, full=(16 * G0, np.deg2rad(2000)), center=True, raw=False):
        self.raw = raw
        self.X, self.fs, self.L, self.center = X, fs, int(round(SEC * fs)), center
        self.M = next(iter(X.values())).shape[1]
        self.full = list(full) if np.ndim(full) == 2 else [full] * self.M   # (acc, gyro) range, one for all IMUs or one per IMU
        self.reference(list(X))
        self.F = {p: [self._unit(x[:, m], 0, len(x), m) for m in range(self.M)] for p, x in X.items()}

    def reference(self, people):
        """Mean and SD per signal (M, 6) of these people only (the training people of a fold): sizes of added faults, input scale of the learned baselines."""
        self.mu = np.mean([np.nanmean(self.X[p], 0) for p in people], 0)
        self.sd = np.sqrt(np.mean([np.nanvar(self.X[p], 0) for p in people], 0))

    def _unit(self, x, a, b, m):
        n = (b - a) // self.L
        return features(np.moveaxis(x[a:a + n * self.L].reshape(n, self.L, 6), 1, 2).astype(float), self.fs, self.full[m])

    def runs(self, p):
        return len(self.F[p][0][0]) // BLOCK

    def batch(self, p, runs=None, broken=None):
        """Runs of person p. broken: list (one per run) of {sensor: [(target, fault)]}, faults in samples of the whole recording."""
        runs = range(self.runs(p)) if runs is None else runs
        f = np.stack([np.stack([self.F[p][m][0][r * BLOCK:(r + 1) * BLOCK] for m in range(self.M)], 1) for r in runs])
        i = np.stack([np.stack([self.F[p][m][1][r * BLOCK:(r + 1) * BLOCK] for m in range(self.M)], 1) for r in runs])
        ok = np.stack([np.stack([self.F[p][m][2][r * BLOCK:(r + 1) * BLOCK] for m in range(self.M)], 1) for r in runs])
        raw = np.stack([self._raw(self.X[p][r * BLOCK * self.L:(r + 1) * BLOCK * self.L]) for r in runs]) if self.raw else None
        cp = np.stack([self._copies(p)[1][r * BLOCK:(r + 1) * BLOCK] for r in runs]) if self.copy else None
        for n, r in enumerate(runs):
            bad = {}
            for m, fs_ in (broken[n] if broken else {}).items():
                a = r * BLOCK * self.L
                x = np.array(self.X[p][a:a + BLOCK * self.L, m], float)
                for cols, q in fs_:
                    y = faults.segment(self.X[p][:, m, cols], q, self.mu[m, cols], self.sd[m, cols])
                    x[q["a"] - a:q["b"] - a, cols] = y[: BLOCK * self.L - (q["a"] - a)]
                f[n, :, m], i[n, :, m], ok[n, :, m] = self._unit(x, 0, len(x), m)
                bad[m] = x
                if raw is not None:
                    raw[n, :, m * 6:(m + 1) * 6] = self._raw(x[:, None], m)
            if cp is not None and bad:
                cp[n] = self._copy_run(p, r, bad)
        f, i = np.where(ok[..., None], f, np.nan), np.where(ok[..., None], i, np.nan)
        A = np.concatenate([f.reshape(*f.shape[:2], -1), np.ones((*f.shape[:2], 1))], -1)
        good = np.isfinite(A).all(-1) & np.isfinite(i).all((-1, -2))     # the same rule for learning, limits and new runs: a window with a missing IMU is not judged
        own = {"inside": i} if cp is None else {"inside": i, "copy": cp}    # copy: finite everywhere, 0 where no match exists
        return dict(A=np.where(good[..., None], A, 0.0)[None], own=own, ok=good, raw=raw)

    # ---- R4-A (plan 5.13): the copy check of every accelerometer and gyroscope against the person's whole recording before the window
    def _streams(self, p):
        """The 2M signals of person p (accelerometer, gyroscope of every IMU), (n, 3) each, a missing sample carrying the last reading (for this
        check only). Kept for the last person asked."""
        if getattr(self, "_cs", (None,))[0] != p:
            raw = [self.X[p][:, m, c] for m in range(self.M) for c in GROUPS]
            ok = [np.isfinite(x) for x in raw]                              # first reading of every channel (n if none): the leading fill
            self._cs = p, [copycheck.ffill(x) for x in raw], [np.where(o.any(0), o.argmax(0), len(o)) for o in ok]
        return self._cs[1]

    def _copies(self, p):
        """Search results of every signal and evidence (windows, M, 2) of every window of person p's whole recording (the windows of self.F),
        computed once per process."""
        cache = self.__dict__.setdefault("_cp", {})
        if p not in cache:
            S, t = self._streams(p), np.arange(len(self.F[p][0][0])) * self.L
            st = [copycheck.search(x, self.L, t) for x in S]
            cache[p] = st, copycheck.evidence(S, np.repeat(np.arange(self.M), 2), self.L, t, st).reshape(len(t), self.M, 2)
        return cache[p]

    def _copy_run(self, p, r, bad):
        """Evidence (BLOCK, M, 2) of run r of person p with the faulty samples bad = {IMU: (BLOCK * L, 6)} in place: a changed signal is the
        whole recording with this run's samples replaced, searched again for the windows whose samples or past it changes; then every signal's
        evidence of the run is synchronised again with exact distances on the changed streams."""
        L, k, P = self.L, *copycheck.blocks(self.L)
        a, b, w = r * BLOCK * L, (r + 1) * BLOCK * L, np.arange(r * BLOCK, (r + 1) * BLOCK)
        t, (st0, _), S, st = w * L, self._copies(p), [], []
        for g, x in enumerate(self._streams(p)):
            m, cols = g // 2, GROUPS[g % 2]
            s, x = {key: v[w] for key, v in st0[g].items()}, x[:b]
            if m in bad:
                seg, y = bad[m][:, cols], x.copy()
                if (self._cs[2][g] >= a).any():                             # the leading fill is not settled before the run: fill the whole
                    z = np.array(self.X[p][:, m, cols], float)              # changed recording
                    z[a:b] = seg
                    y = copycheck.ffill(z)[:b]
                else:                                                       # else the last reading before the run carries into it
                    y[a:b] = copycheck.ffill(np.r_[y[a - 1:a], seg])[1:] if np.isnan(seg).any() else seg
                moved = np.flatnonzero((y != x).any(1))
                if len(moved):
                    redo = t + P * k > moved[0]                               # windows whose samples or past changed
                    new = copycheck.search(y, L, t[redo])
                    for key in s:
                        s[key][redo] = new[key]
                    x = y
            S.append(x), st.append(s)
        return copycheck.evidence(S, np.repeat(np.arange(self.M), 2), L, t, st).reshape(BLOCK, self.M, 2)

    def _raw(self, x, m=None):
        """Signals in healthy SDs, block means down to at most 32 samples per window: (samples, signals)."""
        z = (x - self.mu[slice(None) if m is None else [m]]) / self.sd[slice(None) if m is None else [m]]
        k = max(1, self.L // 32)
        return np.nan_to_num(z.reshape(-1, k, z.shape[1] * 6)).mean(1).astype(np.float32)

    def field(self, people, npart=4, kinds=("between", "inside", "joint")):
        data = {}
        for p in people:
            data[p] = self.batch(p)
        idx = np.arange(self.M * NF).reshape(self.M, NF)
        floor, more = {"between": 1e-6, "inside": 0.02}, {}
        if self.copy:                                                       # R4-A: a kind of its own, out of the joint relation and the baselines
            kinds = tuple(kinds) + (() if "copy" in kinds else ("copy",))
            floor["copy"] = 0.02
            more["flat_kinds"] = tuple(k for k in kinds if k not in ("between", "joint", "copy"))
        fd = Linear(data, self.M, [idx], [idx], (), npart, kinds, floor=floor, center=self.center, **more)
        fd.spw, fd.skip, fd.raw_owner = self.L // max(1, self.L // 32), 0, np.repeat(np.arange(self.M), 6)
        fd.res = resolution(self.L)
        fd.act = (0, idx[:, 3:5].ravel())                                   # R4-B: the two motion energies of every IMU (between features 3, 4)
        return fd


def pamap2(proc, raw=False):
    X = {}
    for p in range(101, 109):
        X[p] = np.load(proc / f"subject{p}.npz")["X"]
    return Imu(X, 100, (16 * G0, np.deg2rad(1500)), raw=raw)


def fresh(name, raw=False):
    """The fresh wearable sets; their loaders refuse to open anything before the freeze (caf/data/fresh.py).
    dsads: 8 people, 5 IMUs, 25 Hz. realdisp: 17 people, 9 IMUs, 50 Hz, ideal placement only. Ranges: largest value the device can report."""
    from caf.data import fresh as f
    if name == "dsads":
        return Imu({p: f.dsads(p)[0] for p in f.DSADS["people"]}, f.DSADS["fs"], [(g * G0, np.deg2rad(1200)) for g in f.DSADS["acc_range_g"]], raw=raw)
    if name == "realdisp":
        return Imu({p: f.realdisp(f"subject{p}_ideal.log")[0] for p in range(1, 18)}, f.REALDISP["fs"], (16 * G0, np.deg2rad(1200)), raw=raw)
    if name == "luo":                                                       # round 2 (plan 7.5); closed until the tag freeze-2
        from caf.data import luo
        return Imu({p: luo.person(p)[0] for p in luo.LUO["people"]}, luo.LUO["fs"], (luo.LUO["acc_range"], luo.LUO["gyro_range"]), raw=raw)
    raise ValueError(name)
