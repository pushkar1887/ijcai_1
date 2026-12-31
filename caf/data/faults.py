"""Added sensor faults, published formulas only (plan 7.3). y = broken, x = healthy, mu/sd = the sensor's mean and SD in healthy training data.

F1 bias, F2 drift, F3 gain      Balaban et al. 2009; sizes F1, F2: Simon 2010 (NASA ProDiMES); F3: SensorFault-Bench 2026
F4 noise                        Sharma et al. 2010
F5 stuck                        Sharma et al. 2010 (CONSTANT); SensorFault-Bench Def. 9
F6 spike, F7 clip               SensorFault-Bench Def. 6 and Table 8; Brandt et al. 2025
F8 loss                         Balaban et al. 2009 (loss of signal)
F9 replay                       Mo & Sinopoli 2009
   replay_noise, replay_gain    round 4 stress tests only (plan 5.13), in no menu: the replay plus fresh white noise at the sensor's own noise
                                level, or times a gain k ~ U(0.95, 1.05) about the healthy mean
F10 misplaced                   Sagha et al. 2013
F11 em, ma, bw                  Moody et al. 1984, real recorded noise (MIT-BIH NSTDB)
F12 abp_*                       Li, Mark & Clifford 2009, written from the paper's equations and parameter ranges
F13 ppg_*                       Paliakaite et al. 2021, sections 2-3 and Figs. 7-9 (day-time)

A fault is a dict (name, a, b, size, seed, parameters). `draw` picks the parameters, `apply` is deterministic given the dict.
"""
from __future__ import annotations

import numpy as np

GENERAL = ("bias", "drift", "gain", "noise", "stuck", "spike", "clip", "loss", "replay")
ECG = ("em", "ma", "bw")
ABP = ("abp_max", "abp_min", "abp_damped", "abp_square", "abp_highfreq", "abp_impulse")
PPG = ("ppg_displacement", "ppg_forearm", "ppg_hand", "ppg_contact")
IMU = GENERAL + ("misplaced",)
# mean length (s), spectral slope (dB/decade) mean and SD, amplitude gamma shape and rate (RMS of artifact / RMS of pulse)
PPG_PAR = {"ppg_displacement": (10.0, -32.34, 6.03, 0.88, 0.04), "ppg_forearm": (1 / 0.22, -29.39, 5.71, 1.44, 0.31),
           "ppg_hand": (1 / 0.18, -25.45, 4.13, 1.40, 0.45), "ppg_contact": (1 / 0.17, -18.12, 4.10, 2.01, 1.24)}


def draw(name, g, size, a, b, n, fs=1.0, win=None, ramp=None, min_lag=None, at=None):
    """One fault on samples [a, b) of a stream of n samples. size: 'large' (medium and large in the plan) or 'small'.
    win: samples per decision window (one spike each); ramp: samples until a drift is complete; min_lag: smallest replay lag in samples.
    at: E6 (plan 10) only, the size itself (bias and drift |d| in SD, noise k), set after the usual draw so that the random stream is
    the same as without it. Returns None if the fault cannot be placed."""
    big = size == "large"
    p = dict(name=name, a=int(a), b=int(b), size=size, seed=int(g.integers(2 ** 31)), fs=float(fs))
    sign = float(g.choice([-1.0, 1.0]))
    if name in ("bias", "drift"):
        p["d"] = sign * float(g.uniform(4, 10) if big else g.uniform(1, 4))
        if name == "drift":
            p["ramp"] = int(ramp or (b - a))
    elif name == "gain":
        lo = g.random() < 0.5
        p["k"] = float((g.uniform(.25, .5) if lo else g.uniform(1.5, 2)) if big else (g.uniform(.5, .9) if lo else g.uniform(1.1, 1.5)))
    elif name == "noise":
        p["k"] = float(g.choice([1.5, 3.0]) if big else 0.5)
    elif name == "spike":
        p.update(h=sign * float(g.uniform(4, 7.5) if big else g.uniform(1, 4)), win=int(win or (b - a)))
    elif name == "clip":
        p["k"] = float(g.uniform(1, 2) if big else g.uniform(2, 3))
    elif name in ("replay", "replay_noise", "replay_gain"):
        lag = int(min_lag or (b - a))
        if a - lag < 0:
            return None
        p["lag"] = int(g.integers(lag, a + 1))
        if name == "replay_gain":                                           # drawn after the lag, so "replay" draws exactly as before
            p["k"] = float(g.uniform(0.95, 1.05))
    elif name == "misplaced":
        v = g.standard_normal(3)
        p.update(axis=(v / np.linalg.norm(v)).tolist(), deg=float(g.uniform(30, 60) if big else g.uniform(10, 30)))
    elif name in ECG:
        p.update(snr=float(g.choice([0.0, 6.0]) if big else 12.0), pos=float(g.random()))
    elif name == "stuck" and a < 1:
        return None
    if at is not None:                                                      # E6: the grid value instead of the drawn size
        if name in ("bias", "drift"):
            p["d"] = sign * float(at)
        elif name == "noise":
            p["k"] = float(at)
        else:
            raise ValueError(f"no size grid for {name}")
    return p


def rotation(axis, deg):
    k, t = np.asarray(axis, float), np.deg2rad(deg)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def apply(x, f, mu=0.0, sd=1.0, bank=None):
    """Broken copy of x, (T,) or (T, C). Missing samples stay missing (except where the sensor is stuck, lost or replayed)."""
    y = np.array(x, float)
    y[f["a"]:f["b"]] = segment(x, f, mu, sd, bank)
    return y


def held(x, per, phase, name, g, size, a, b, win, ramp, min_lag, at=None):
    """A fault on a sensor that updates every `per`-th sample (first update at `phase`) and holds its value in between: the fault is added to the
    sensor's own readings, then they are held as before. Times in samples of x. Returns (broken copy of x, fault in readings) or (None, None).
    Adding the fault at every sample instead would break the hold, which no real analyser does and which any detector of noise would notice."""
    if per == 1:
        f = draw(name, g, size, a, b, len(x), win=win, ramp=ramp, min_lag=min_lag, at=at)
        return (None, None) if f is None else (apply(x, f), f)
    u = x[phase::per]
    up = lambda t: -((phase - t) // per)                                    # noqa: E731  first reading at or after sample t
    f = draw(name, g, size, up(a), min(up(b), len(u)), len(u), win=max(1, win // per), ramp=max(1, ramp // per), min_lag=max(1, min_lag // per),
             at=at)
    if f is None:
        return None, None
    y = np.array(x, float)
    y[phase:] = np.repeat(apply(u, f), per)[: len(x) - phase]
    return y, f


def segment(y, f, mu=0.0, sd=1.0, bank=None):
    """Only the broken samples [a, b) of stream y; y itself is not copied or changed."""
    a, b, n, g, N = f["a"], f["b"], f["name"], np.random.default_rng(f["seed"]), f["b"] - f["a"]
    s = np.array(y[a:b], float)
    if n == "bias":
        s = s + f["d"] * sd
    elif n == "drift":
        r = np.minimum(np.arange(1, N + 1) / f["ramp"], 1.0)
        s = s + (r if y.ndim == 1 else r[:, None]) * f["d"] * sd
    elif n == "gain":
        s = mu + f["k"] * (s - mu)
    elif n == "noise":
        s = s + g.standard_normal(s.shape) * f["k"] * sd
    elif n == "stuck":
        i = a - 1
        while i > 0 and not np.isfinite(y[i]).all():
            i -= 1
        s = np.broadcast_to(np.nan_to_num(y[i]), s.shape).copy()
    elif n == "spike":
        s = s.copy()
        for c in range(0, N, f["win"]):
            s[c + int(g.integers(0, min(f["win"], N - c)))] += f["h"] * sd
    elif n == "clip":
        s = np.clip(s, mu - f["k"] * sd, mu + f["k"] * sd)
    elif n == "loss":
        s = g.standard_normal(s.shape) * 0.01 * sd
    elif n == "replay":
        s = y[a - f["lag"]:b - f["lag"]].copy()
    elif n == "replay_noise":                                               # white noise at the sensor's own level: SD of second differences
        w = np.asarray(y[max(0, a - 10 * N):a], float)                      # over the ten fault lengths before the fault, over sqrt(6)
        sn = np.nanstd(np.diff(w, 2, axis=0), axis=0) / np.sqrt(6.0) if len(w) > 2 else np.zeros(s.shape[1:])
        s = y[a - f["lag"]:b - f["lag"]].copy() + g.standard_normal(s.shape) * np.nan_to_num(sn)
    elif n == "replay_gain":
        s = mu + f["k"] * (y[a - f["lag"]:b - f["lag"]] - mu)
    elif n == "misplaced":
        R = rotation(f["axis"], f["deg"])
        s = s.copy()
        for c in range(0, y.shape[1], 3):
            s[:, c:c + 3] = s[:, c:c + 3] @ R.T
    elif n in ECG:
        z = bank[n]
        i = int(f["pos"] * (len(z) - N - 1))
        z = z[i:i + N] - z[i:i + N].mean()
        w = y[max(0, a - 10 * N):a]
        s = s + z * np.sqrt(np.nanvar(w) / max(z.var(), 1e-12) / 10 ** (f["snr"] / 10))
    elif n in ABP:
        s = abp(np.where(np.isfinite(s), s, np.nanmedian(y[max(0, a - 10 * N):b])), n, g, f["fs"])
    elif n in PPG:
        s = s + ppg(N, n, g, f["fs"]) * np.nanstd(y[max(0, a - 10 * N):a])
    else:
        raise ValueError(n)
    return s


# ------------------------------------------------------------------------------------------------ F12, Li, Mark & Clifford 2009
def _fir(x, lo, hi, fs):
    """Zero-phase Kaiser-window band-pass or low-pass (lo = 0), as in the paper."""
    from scipy.signal import filtfilt, firwin, kaiserord
    n, beta = kaiserord(40.0, 2.0 / (fs / 2))
    n = min(n | 1, max(3, (len(x) // 3 - 1) | 1))
    h = firwin(n, hi if lo == 0 else [lo, hi], window=("kaiser", beta), pass_zero=lo == 0, fs=fs)
    return filtfilt(h, [1.0], x, padlen=min(3 * n, len(x) - 1))


def abp(x, name, g, fs):
    N, t = len(x), np.arange(1, len(x) + 1) / fs
    lo, hi = float(x.min()), float(x.max())
    lam = g.uniform(.25, 1.0)                                               # rate of saturation
    if name == "abp_max":                                                   # Eq. 1: rise to 200 +- 10 mmHg
        return lo + (g.normal(200, 10) - lo) * np.tanh(lam * t / 2 * min(1.0, 20 / t[-1]) * 5)
    if name == "abp_min":                                                   # Eqs. 2, 3: fall to the minimum, then return
        m = int(N * g.uniform(.6, .75))
        down = 1 - np.tanh(lam * t[:m] * 5 * min(1.0, 20 / t[-1]) / 2)
        v = np.linspace(-1, 1, N - m) * np.clip(N / (10 * fs), 2, 6)
        up = (np.tanh(v) + 1) / 2
        env = np.r_[down, np.maximum(up, down[-1] if m else 0.0)]
        return lo + (x - lo) * env * g.uniform(.5, .7) ** (np.arange(N) < m)
    if name == "abp_damped":                                                # shrinking pulse pressure, 5-10 Hz low-pass
        p = N * g.uniform(.05, .2)
        return lo + _fir((x - lo) * (N - np.arange(1, N + 1) + p) / (N + p), 0, 6.0, fs)
    if name == "abp_square":                                                # flush test: pieces of random length between 0 and the maximum
        y, i, on, top = np.zeros(N), 0, True, 200.0 if hi < 200 else 250.0 if hi < 250 else 300.0
        while i < N:
            k = int(g.uniform(.2, 5.0) * fs)
            y[i:i + k] = top if on else 0.0
            i, on = i + k, not on
        return y
    if name == "abp_highfreq":                                              # brown noise, 1.5-18 Hz
        z = _fir(np.cumsum(g.standard_normal(max(N, int(6 * fs))))[:N], 1.5, 18.0, fs)
        z = (z - z.min()) / max(np.ptp(z), 1e-12)
        return np.clip(x + (z - z.mean()) * (hi - lo) * 2, 0, 300)
    z = np.sinc((np.arange(N) - N * g.uniform(.2, .8)) / (fs * g.uniform(.1, 1.0)))     # Eq. 4: central lobe of a sinc
    c = int(z.argmax())
    neg = np.flatnonzero(z <= 0)
    l, r = neg[neg < c].max(initial=-1), neg[neg > c].min(initial=N)
    z[: l + 1], z[r:] = 0.0, 0.0
    return np.clip(x + z * (hi - lo) * g.uniform(1, 3), 0, 300)


# ------------------------------------------------------------------------------------------------ F13, Paliakaite et al. 2021
def ppg(N, name, g, fs):
    """Artifact signal relative to a pulse of unit RMS: noise with a given spectral slope above 0.5 Hz, artifacts and pauses of random length."""
    dur, mu, sd, shape, rate = PPG_PAR[name]
    out, i = np.zeros(N), 0
    while i < N:
        n = max(int(4 * fs), int(g.exponential(dur) * fs))                  # 4 s is the shortest artifact in the paper
        f = np.fft.rfftfreq(n, 1 / fs)
        h = np.where(f >= 0.5, np.maximum(f, 0.5) / 0.5, 0.0)
        h = np.where(h > 0, np.power(np.maximum(h, 1e-9), g.normal(mu, sd) / 20), 0.0)      # dB per decade of power -> amplitude
        z = np.fft.irfft(np.fft.rfft(g.standard_normal(n)) * h, n)
        z *= g.gamma(shape, 1 / rate) / max(z.std(), 1e-12)
        m = min(n, N - i)
        out[i:i + m] = z[:m]
        i += n + int(g.exponential(1 / 0.15) * fs)                          # artifact-free gap, rate 0.15 per second
    return out
