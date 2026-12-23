"""Loader for the hydraulic test rig (UCI 447; Helwig, Pignanelli & Schuetze 2015), a round-2 blind test set (plan 7.5).

Closed until the git tag `freeze-2` exists: `allowed` lets through only the labels (profile.txt) and the two documentation files.
Written from documentation.txt, description.txt, profile.txt and the first 2 lines of PS1.txt (tab-separated, one cycle per row,
6000 plain decimal values, LF, no header). No sensor signal was looked at. Nothing is scored here. Run Python on this download with -I.
"""
from __future__ import annotations

import io
import zipfile

import numpy as np

from caf.data import fresh

ZIP = fresh.RAW / "hydraulic" / "hydraulic.zip"
# The virtual sensors CE, CP, SE are computed from other sensors and are left out. `healthy` names the one file whose first 2 lines
# were read once, by hand, to learn the format; it is NOT opened by `allowed` before the tag.
HYD = dict(sensors=("PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4", "VS1"),
           rate=dict(PS1=100, PS2=100, PS3=100, PS4=100, PS5=100, PS6=100, EPS1=100, FS1=10, FS2=10, TS1=1, TS2=1, TS3=1, TS4=1, VS1=1),
           units=dict(PS1="bar", PS2="bar", PS3="bar", PS4="bar", PS5="bar", PS6="bar", EPS1="W", FS1="l/min", FS2="l/min",
                      TS1="degC", TS2="degC", TS3="degC", TS4="degC", VS1="mm/s"),
           virtual=("CE", "CP", "SE"), cycle_s=60, healthy="PS1.txt")
PROFILE = ("cooler", "valve", "pump", "accumulator", "stable")       # %, %, 0/1/2 leakage, bar, 1 = static conditions maybe not reached
OPEN = ("profile.txt", "documentation.txt", "description.txt")


def allowed(name):
    if name in OPEN or fresh.frozen("freeze-2"):
        return name
    raise fresh.Closed(f"hydraulic: {name} stays closed until the tag freeze-2 exists (plan 7.5)")


def _table(z, name, cols):
    x = np.loadtxt(io.StringIO(z.read(allowed(name)).decode("ascii")), delimiter="\t", dtype=np.float64, ndmin=2)
    if x.shape[1] != cols:
        raise ValueError(f"{name}: {x.shape[1]} values per row, expected {cols}")
    return x


def profile(path=ZIP):
    """Labels per cycle: (cycles, 5) int array, columns PROFILE."""
    with zipfile.ZipFile(path) as z:
        p = _table(z, "profile.txt", len(PROFILE))
    if (p != np.round(p)).any():
        raise ValueError("profile.txt: labels are not whole numbers")
    return p.astype(int), PROFILE


def signals(path=ZIP):
    """(cycles, 60, 14) float64: every sensor in HYD['sensors'] order, averaged to 1 Hz (mean of each block of `rate` samples)."""
    T = HYD["cycle_s"]
    with zipfile.ZipFile(path) as z:
        n = len(_table(z, "profile.txt", len(PROFILE)))
        out = []
        for s in HYD["sensors"]:
            r = HYD["rate"][s]
            x = _table(z, f"{s}.txt", T * r)
            if len(x) != n:
                raise ValueError(f"{s}.txt: {len(x)} cycles, profile.txt has {n}")
            out.append(x.reshape(n, T, r).mean(2))
    return np.stack(out, -1)
