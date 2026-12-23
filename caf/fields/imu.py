"""Wearables: several IMUs on one person. World = person, run = two minutes of the recording, base window = 2.56 s.

Between: mean acceleration per axis and log motion energy (acceleration, rotation) of one IMU from the other IMUs.
Inside, per IMU: gravity has length g; gravity turns the way the gyroscope says; the noise floor cannot drop; samples stuck at the
window's extremes; spikes; readings outside the device's range; roughness (white noise on a smooth movement).
"""
from __future__ import annotations

import numpy as np

from caf.data import faults
from caf.fields.linear import Linear

G0, CHECKS = 9.81, ("gravity", "turn", "quiet", "flat_top", "spike", "range", "rough")
SEC, BLOCK, NF = 2.56, 48, 5                                                # window (s), windows per run, between features per IMU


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
        for n, r in enumerate(runs):
            for m, fs_ in (broken[n] if broken else {}).items():
                a = r * BLOCK * self.L
                x = np.array(self.X[p][a:a + BLOCK * self.L, m], float)
                for cols, q in fs_:
                    y = faults.segment(self.X[p][:, m, cols], q, self.mu[m, cols], self.sd[m, cols])
                    x[q["a"] - a:q["b"] - a, cols] = y[: BLOCK * self.L - (q["a"] - a)]
                f[n, :, m], i[n, :, m], ok[n, :, m] = self._unit(x, 0, len(x), m)
                if raw is not None:
                    raw[n, :, m * 6:(m + 1) * 6] = self._raw(x[:, None], m)
        f, i = np.where(ok[..., None], f, np.nan), np.where(ok[..., None], i, np.nan)
        A = np.concatenate([f.reshape(*f.shape[:2], -1), np.ones((*f.shape[:2], 1))], -1)
        good = np.isfinite(A).all(-1) & np.isfinite(i).all((-1, -2))     # the same rule for learning, limits and new runs: a window with a missing IMU is not judged
        return dict(A=np.where(good[..., None], A, 0.0)[None], own={"inside": i}, ok=good, raw=raw)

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
        fd = Linear(data, self.M, [idx], [idx], (), npart, kinds, floor={"between": 1e-6, "inside": 0.02}, center=self.center)
        fd.spw, fd.skip, fd.raw_owner = self.L // max(1, self.L // 32), 0, np.repeat(np.arange(self.M), 6)
        fd.res = resolution(self.L)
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
