"""Luo et al. 2020, "A database of human gait performance on irregular and uneven surfaces collected by wearable sensors",
Scientific Data 7:219. figshare 11980971, file "input data_SD.zip" (CC0, md5 f96a7d079ed9d5517dcf86a701eff54a), kept as
data/raw/luo2020/input_data_SD.zip and read straight from the zip.

A blind test set: closed until the git tag `freeze-2` exists. Before that, `allowed` refuses every member except the one example
(participant 1, trial 1 = calibration, trunk). Written from the paper, the member names and that one file. Nothing is scored here.
Run Python on this download with -I.

Members (names only): "input data_SD/<person>/<trial>-000_00B432<id>.txt.csv", persons 1-30, trials 1-57 (1-3 calibration), the same
six ids for every person, 10260 files; plus one "<trial>.mtb" per trial (not read; 1/22(1).mtb and 25/5(1).mtb are extra copies).
Ids, paper Table 4: CC trunk, 95 wrist, 93 right thigh, 8B left thigh, 9B right shank, B6 left shank.

File (the example): no header lines, one line of 30 column names, then one row per sample, fields separated by ", ", empty fields left
blank: PacketCounter, SampleTimeFine (blank), Acc_X..Z, FreeAcc_X..Z, Gyr_X..Z, Mag_X..Z, VelInc_X..Z, OriInc_q0..q3, Roll, Pitch, Yaw,
Latitude, Longitude, Altitude, Vel_X..Z. Acc is in m/s2 (sensor frame, gravity included) and Gyr in rad/s, so nothing is rescaled: in
the example's first rows VelInc = Acc / 100 Hz and the vector part of OriInc = Gyr / 2 / 100 Hz.
"""
from __future__ import annotations

import io
import re
import zipfile
from functools import reduce

import numpy as np

from caf.data import fresh

ZIP = fresh.RAW / "luo2020" / "input_data_SD.zip"
IDS = {"CC": "trunk", "95": "wrist", "93": "right_thigh", "8B": "left_thigh", "9B": "right_shank", "B6": "left_shank"}
LUO = dict(people=list(range(1, 31)), fs=100, sensors=("trunk", "wrist", "right_thigh", "left_thigh", "right_shank", "left_shank"),
           acc_range=160.0,                 # +-160 m/s2 (about 16.3 g), Xsens MTw Awinda product page; the files carry no header
           gyro_range=np.deg2rad(2000),     # +-2000 deg/s, same page
           healthy="input data_SD/1/1-000_00B432CC.txt.csv")
NAME = re.compile(r"^input data_SD/(\d+)/(\d+)-000_00B432([0-9A-Fa-f]{2})\.txt\.csv$")
COUNTER, CHANNELS = "PacketCounter", ("Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z")
WRAP = 1 << 16                              # PacketCounter is 16 bit (the example starts at 24441), so it wraps inside some trials


def allowed(name):
    if name != LUO["healthy"] and not fresh.frozen("freeze-2"):
        raise fresh.Closed(f"luo2020: {name} stays closed until the tag freeze-2 exists")
    return name


def parse(name):
    """(person, trial, sensor) of a sensor file, None for anything else (folders, .mtb files)."""
    m = NAME.match(name)
    if m is None:
        return None
    if m[3].upper() not in IDS:
        raise ValueError(f"{name}: unknown sensor id {m[3]}")
    return int(m[1]), int(m[2]), IDS[m[3].upper()]


def _index(z):
    """{person: {trial: {sensor: member}}} from member names only."""
    out = {}
    for n in z.namelist():
        k = parse(n)
        if k:
            out.setdefault(k[0], {}).setdefault(k[1], {})[k[2]] = n
    return out


def trials(person):
    """The person's trial numbers in order, from member names only."""
    with zipfile.ZipFile(ZIP) as z:
        return sorted(_index(z).get(person, {}))


def _read(z, name):
    """PacketCounter (int64) and (rows, 6) acceleration then angular rate. Blank cells are NaN; rows without a counter are dropped."""
    import pandas as pd
    want = (COUNTER,) + CHANNELS
    d = pd.read_csv(io.BytesIO(z.read(allowed(name))), sep=",", skipinitialspace=True, usecols=lambda c: c.strip() in want, dtype=str)
    d.columns = [c.strip() for c in d.columns]
    if sorted(d.columns) != sorted(want):
        raise ValueError(f"{name}: columns {list(d.columns)}, expected {list(want)}")
    num = lambda c: pd.to_numeric(d[c].str.strip(), errors="coerce").to_numpy(float)       # noqa: E731
    c, x = num(COUNTER), np.stack([num(k) for k in CHANNELS], 1)
    ok = np.isfinite(c)
    return c[ok].astype(np.int64), x[ok]


def _unwrap(c, ref):
    """16-bit counter to a running count, its start put within half a wrap of ref so that the six sensors of a trial agree."""
    u = c[0] + np.concatenate([[0], np.cumsum(np.diff(c) % WRAP)]).astype(np.int64)
    return u + WRAP * int(np.round((ref - u[0]) / WRAP))


def _trial(z, members, L):
    """(n, 6, 6) for one trial: the samples whose counter is in all six files, in counter order, cut to whole L-sample windows."""
    us, xs, ref = [], [], None
    for s in LUO["sensors"]:
        c, x = _read(z, members[s])
        if len(c) == 0:
            return np.zeros((0, 6, 6))
        ref = c[0] if ref is None else ref
        u, first = np.unique(_unwrap(c, ref), return_index=True)        # a repeated counter keeps its first row
        us.append(u)
        xs.append(x[first])
    common = reduce(lambda a, b: np.intersect1d(a, b, assume_unique=True), us)
    X = np.stack([x[np.searchsorted(u, common)] for u, x in zip(us, xs)], 1)
    return X[: len(X) // L * L]


def person(p, L=256):
    """X (T, 6, 6) float64: Acc_X..Z (m/s2) then Gyr_X..Z (rad/s) of the six sensors in LUO['sensors'] order, the person's trials in
    trial order (calibration trials 1-3 included), each aligned on PacketCounter (a sample missing in any of the six files is dropped)
    and cut to whole L-sample windows (tail dropped). A trial with fewer than L common samples is left out.
    info = dict(trial_starts=[first row of each kept trial in X], trials=[its trial number])."""
    with zipfile.ZipFile(ZIP) as z:
        idx = _index(z).get(p)
        if not idx:
            raise KeyError(f"luo2020: no files for person {p}")
        X, starts, kept, n = [], [], [], 0
        for t in sorted(idx):
            if set(idx[t]) != set(LUO["sensors"]):
                raise ValueError(f"luo2020: person {p} trial {t} has sensors {sorted(idx[t])}")
            x = _trial(z, idx[t], L)
            if len(x):
                X.append(x)
                starts.append(n)
                kept.append(t)
                n += len(x)
    return (np.concatenate(X) if X else np.zeros((0, 6, 6))), dict(trial_starts=starts, trials=kept)
