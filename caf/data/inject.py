"""Sensor-fault injection with an exact, replayable log (plan §10, X0 step 5).

Conventions
- A *stream* is an array of shape (T, C): T samples of the C signals of ONE sensor
  (e.g. the 6 accelerometer + gyroscope signals of one IMU, or one ECG lead with C = 1).
- A multi-sensor recording is an array of shape (T, M, C).
- Every fault is a `Fault` record. All randomness is drawn when the fault is *scheduled*
  and stored in `params` (including a private seed), so `apply` is deterministic and the
  log alone reproduces the corrupted data.
- Originals are never modified; every function returns a copy.

Families follow the SensorFault taxonomy (value / timing / availability), plus semantic
faults (mimic: a plausible segment of the same sensor from another time), placement faults
(IMU rotation, axis swap) and ECG faults (real NSTDB noise, lead-off).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np

FAMILIES = {
    "value": ("bias", "gain", "drift", "spikes", "saturation", "noise_burst"),
    "timing": ("stuck", "delay", "hold"),
    "availability": ("dropout", "flatline"),
    "semantic": ("mimic",),
    "placement": ("rotation", "axis_swap"),
    "ecg": ("nstdb", "lead_off"),
}
ALL_FAMILIES = tuple(f for fams in FAMILIES.values() for f in fams)

# Default parameter ranges (drawn uniformly when a fault is scheduled).
RANGES = {
    "bias": {"k": (1.0, 3.0)},              # offset of k robust-SDs, random sign
    "gain": {"g_low": (0.5, 0.8), "g_high": (1.25, 2.0)},
    "drift": {"k": (2.0, 4.0)},             # linear ramp reaching k robust-SDs
    "spikes": {"rate": (0.005, 0.02), "k": (4.0, 8.0)},
    "saturation": {"q": (0.05, 0.2)},       # clip at the q / 1-q quantiles of the clean stream
    "noise_burst": {"snr_db": (0.0, 10.0)},
    "delay": {"d_s": (0.5, 2.0)},           # timestamp lag in seconds
    "hold": {"m_s": (0.2, 1.0)},            # sample-and-hold period in seconds
    "mimic": {"min_offset_s": 60.0},        # source segment at least this far away
    "rotation": {"deg": (30.0, 90.0)},
    "nstdb": {"snr_db": (0.0, 12.0)},
    "lead_off": {"floor": 0.02},            # residual noise as a fraction of the robust SD
}


@dataclass
class Fault:
    family: str
    sensor: int
    start: int                      # first corrupted sample (inclusive)
    end: int                        # last corrupted sample + 1
    params: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Fault(**d)


def robust_std(x, axis=0):
    """1.4826 * MAD per column, falling back to the SD when the MAD is zero (NaN-aware)."""
    x = np.asarray(x, float)
    med = np.nanmedian(x, axis=axis, keepdims=True)
    s = 1.4826 * np.nanmedian(np.abs(x - med), axis=axis)
    sd = np.nanstd(x, axis=axis)
    return np.where(s > 0, s, sd + 1e-12)


def rotation_matrix(axis, deg):
    """Rodrigues rotation matrix for a unit axis and an angle in degrees."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    th = np.deg2rad(deg)
    Kx = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def apply(stream, f, source=None, noise_bank=None, scale=None):
    """Return a corrupted copy of one sensor stream (T, C) or (T,) according to fault `f`.

    source     : the ORIGINAL clean stream of the same sensor (defaults to `stream`). Reference
                 values (robust SD, clip quantiles, stuck value, delayed and mimic copies) come
                 from it, so earlier faults on the same stream never leak into later ones.
    noise_bank : dict name -> 1-D noise array at the stream's sampling rate ('nstdb')
    scale      : per-column scale (defaults to the robust SD of the clean stream)
    """
    x0 = np.asarray(stream, float)
    squeeze = x0.ndim == 1
    x = (x0[:, None] if squeeze else x0).copy()
    clean = x.copy() if source is None else np.asarray(source, float).reshape(x.shape)
    a, b = int(f.start), int(f.end)
    n, C = b - a, x.shape[1]
    if not (0 <= a < b <= len(x)):
        raise ValueError(f"fault window [{a}, {b}) outside stream of length {len(x)}")
    p = f.params
    rng = np.random.default_rng(p.get("seed", 0))
    sd = robust_std(clean) if scale is None else np.broadcast_to(np.asarray(scale, float), (C,))
    seg = x[a:b]
    fam = f.family

    if fam == "bias":
        seg += p["sign"] * p["k"] * sd
    elif fam == "gain":
        seg *= p["g"]
    elif fam == "drift":
        seg += p["sign"] * np.linspace(0.0, 1.0, n)[:, None] * p["k"] * sd
    elif fam == "spikes":
        hit = rng.random(n) < p["rate"]
        seg[hit] += rng.choice([-1.0, 1.0], size=(int(hit.sum()), C)) * p["k"] * sd
    elif fam == "saturation":
        lo = np.nanquantile(clean, p["q"], axis=0)
        hi = np.nanquantile(clean, 1 - p["q"], axis=0)
        seg[:] = np.clip(seg, lo, hi)
    elif fam == "noise_burst":
        power = np.nanvar(seg, axis=0)
        seg += rng.standard_normal((n, C)) * np.sqrt(power / 10 ** (p["snr_db"] / 10))
    elif fam == "stuck":
        seg[:] = clean[a - 1] if a > 0 else clean[a]
    elif fam == "delay":
        d = int(p["d"])
        seg[:] = clean[a - d:b - d]
    elif fam == "hold":
        m = max(1, int(p["m"]))
        seg[:] = seg[(np.arange(n) // m) * m]
    elif fam == "dropout":
        seg[:] = np.nan
    elif fam == "flatline":
        seg[:] = p.get("value", 0.0)
    elif fam == "mimic":
        s0 = int(p["src_start"])
        seg[:] = clean[s0:s0 + n]
    elif fam == "rotation":
        R = np.asarray(p["R"], float)
        for g in p["groups"]:
            seg[:, g] = seg[:, g] @ R.T
    elif fam == "axis_swap":
        for g, perm in zip(p["groups"], p["perms"]):
            seg[:, g] = seg[:, [g[i] for i in perm]]
    elif fam == "nstdb":
        if noise_bank is None or p["record"] not in noise_bank:
            raise ValueError("nstdb fault needs noise_bank with record " + str(p.get("record")))
        noise = np.asarray(noise_bank[p["record"]], float)
        o = int(p["noise_start"])
        nz = noise[o:o + n]
        nz = (nz - nz.mean()) / (nz.std() + 1e-12)
        power = np.nanvar(seg, axis=0)
        seg += nz[:, None] * np.sqrt(power / 10 ** (p["snr_db"] / 10))
    elif fam == "lead_off":
        seg[:] = p.get("level", 0.0) + rng.standard_normal((n, C)) * p["floor"] * sd
    else:
        raise ValueError("unknown fault family: " + fam)

    x[a:b] = seg
    return x[:, 0] if squeeze else x


def draw_params(family, rng, fs, start, length, T, n_cols=1, groups=None, noise_lengths=None):
    """Draw the parameters of one fault. Returns a params dict (always contains 'seed')."""
    r = RANGES.get(family, {})
    p = {"seed": int(rng.integers(2 ** 31))}
    if family in ("bias", "drift"):
        p.update(k=float(rng.uniform(*r["k"])), sign=float(rng.choice([-1.0, 1.0])))
    elif family == "gain":
        lo_or_hi = r["g_low"] if rng.random() < 0.5 else r["g_high"]
        p.update(g=float(rng.uniform(*lo_or_hi)))
    elif family == "spikes":
        p.update(rate=float(rng.uniform(*r["rate"])), k=float(rng.uniform(*r["k"])))
    elif family == "saturation":
        p.update(q=float(rng.uniform(*r["q"])))
    elif family in ("noise_burst", "nstdb"):
        p.update(snr_db=float(rng.uniform(*r["snr_db"])))
    elif family == "delay":
        p.update(d=max(1, int(round(rng.uniform(*r["d_s"]) * fs))))
    elif family == "hold":
        p.update(m=max(2, int(round(rng.uniform(*r["m_s"]) * fs))))
    elif family == "mimic":
        off = int(r["min_offset_s"] * fs)
        cand = np.r_[np.arange(0, max(0, start - off - length + 1)),
                     np.arange(min(T, start + length + off), max(0, T - length + 1))]
        if len(cand) == 0:
            return None
        p.update(src_start=int(rng.choice(cand)), min_offset=off)
    elif family in ("rotation", "axis_swap"):
        g = groups if groups is not None else [list(range(i, i + 3)) for i in range(0, n_cols - n_cols % 3, 3)]
        if not g:
            return None
        p["groups"] = [list(map(int, gg)) for gg in g]
        if family == "rotation":
            axis = rng.standard_normal(3)
            deg = float(rng.uniform(*r["deg"]))
            p.update(axis=(axis / np.linalg.norm(axis)).tolist(), deg=deg,
                     R=rotation_matrix(axis, deg).tolist())
        else:
            perms = []
            for _ in g:
                perm = list(rng.permutation(3))
                while perm == [0, 1, 2]:
                    perm = list(rng.permutation(3))
                perms.append([int(i) for i in perm])
            p["perms"] = perms
    if family == "nstdb":
        name = str(rng.choice(sorted(noise_lengths))) if noise_lengths else "em"
        n_noise = (noise_lengths or {}).get(name, length)
        p.update(record=name, noise_start=int(rng.integers(0, max(1, n_noise - length + 1))))
    elif family == "lead_off":
        p.update(floor=float(r["floor"]))
    elif family == "flatline":
        p.update(value=0.0)
    return p


def schedule(T, n_sensors, fs, families, rng, coverage=0.2, burst_s=(10.0, 120.0),
             changes=None, near_change=0.5, near_s=10.0, one_at_a_time=True, min_gap_s=5.0,
             n_cols=1, groups=None, noise_lengths=None, sensors=None, max_tries=10000):
    """Schedule non-overlapping faults covering about `coverage` of the stream.

    changes      : sample indices of true state changes; a fraction `near_change` of bursts
                   starts within +-near_s seconds of one (fills the corrupted-changing cell)
    one_at_a_time: if True, no two faults overlap in time on any sensors (one faulty sensor
                   at a time); otherwise overlaps are only forbidden on the same sensor
    """
    sensors = list(range(n_sensors)) if sensors is None else list(sensors)
    changes = np.asarray([] if changes is None else changes, int)
    lo, hi = int(burst_s[0] * fs), int(burst_s[1] * fs)
    gap, near = int(min_gap_s * fs), int(near_s * fs)
    budget = coverage * T
    faults, used, tries = [], 0, 0
    while used < budget and tries < max_tries:
        tries += 1
        length = int(rng.integers(lo, hi + 1))
        if length >= T:
            continue
        if len(changes) and rng.random() < near_change:
            c = int(rng.choice(changes))
            start = int(np.clip(c + rng.integers(-near, near + 1), 0, T - length))
        else:
            start = int(rng.integers(0, T - length + 1))
        sensor = int(rng.choice(sensors))
        fam = str(rng.choice(families))
        if fam == "delay":
            start = max(start, int(RANGES["delay"]["d_s"][1] * fs) + 1)
            if start + length > T:
                continue
        clash = any((one_at_a_time or f.sensor == sensor) and start < f.end + gap and f.start < start + length + gap
                    for f in faults)
        if clash:
            continue
        params = draw_params(fam, rng, fs, start, length, T, n_cols=n_cols, groups=groups,
                             noise_lengths=noise_lengths)
        if params is None:
            continue
        faults.append(Fault(fam, sensor, start, start + length, params))
        used += length
    return sorted(faults, key=lambda f: f.start)


def inject(X, faults, noise_bank=None):
    """Apply faults to a clean recording X (T, M, C) or (T, M).

    Returns (corrupted copy, ground-truth fault mask of shape (T, M)). Every fault takes its
    reference values from the original clean X (see `apply`).
    """
    X = np.asarray(X, float)
    squeeze = X.ndim == 2
    X3 = X[..., None] if squeeze else X
    Y = X3.copy()
    mask = np.zeros(Y.shape[:2], bool)
    for f in faults:
        Y[:, f.sensor] = apply(Y[:, f.sensor], f, source=X3[:, f.sensor], noise_bank=noise_bank)
        mask[f.start:f.end, f.sensor] = True
    return (Y[..., 0] if squeeze else Y), mask


def save_log(faults, path):
    with open(path, "w") as fh:
        json.dump([f.to_dict() for f in faults], fh, indent=1)


def load_log(path):
    with open(path) as fh:
        return [Fault.from_dict(d) for d in json.load(fh)]
