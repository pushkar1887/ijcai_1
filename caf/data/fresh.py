"""Loaders for the FRESH datasets (plan 7.2, 7.4), written from documentation, file names, column names and one healthy file each.

Closed until the freeze: without the git tag `freeze-1`, `allowed` refuses every file except the one healthy example per dataset.
Every loader returns raw streams in m/s2 and rad/s (wearables) or engineering units (plants). Nothing is scored here.
Run Python on these downloads with -I.
"""
from __future__ import annotations

import io
import re
import subprocess
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW, G0 = ROOT / "data" / "raw", 9.81
HEALTHY = {"dsads": "data/a01/p1/s01.txt", "hugadb": "Data/HuGaDB_v1_walking_01_00.txt", "realdisp": "subject1_ideal.log",
           "lbnl": "LBNL_FDD_Dataset_SDAHU/AHU_annual.csv", "3w": "0/WELL-00001_20170201010207.parquet",
           "vtac": "annotated_waveforms/003c13/003c13_0115", "mmtep": "mode1_idv01.npz"}


class Closed(RuntimeError):
    pass


_FROZEN = set()                                                             # tags already found: a tag that exists stays (one git call per tag)


def frozen(tag="freeze-1"):
    """True once the git tag exists. freeze-1: the first fresh sets (plan 7.4); freeze-2: VOUCH-2 and the round-2 fresh sets (plan 7.5).
    A found tag is remembered: the loaders ask once per file, and on Windows each git call costs about 60 ms (9,120 DSADS files: 9 minutes)."""
    if tag in _FROZEN:
        return True
    r = subprocess.run(["git", "-C", str(ROOT), "tag", "--list", tag], capture_output=True, text=True)
    ok = r.returncode == 0 and r.stdout.strip() == tag
    if ok:
        _FROZEN.add(tag)
    return ok


def allowed(data, name):
    if name != HEALTHY[data] and not frozen():
        raise Closed(f"{data}: {name} stays closed until the tag freeze-1 exists (plan 7.4)")
    return name


def _read(z, data, name):
    return z.read(allowed(data, name))


# ------------------------------------------------------------------------------------------------ DSADS (UCI 256)
# 19 activities, 8 people, 60 segments of 5 s at 25 Hz; 45 columns = 5 units (torso, right arm, left arm, right leg, left leg) x
# (acceleration, rotation, magnetic field) x 3. Segments of one activity are consecutive.
DSADS = dict(fs=25.0, units=("torso", "right arm", "left arm", "right leg", "left leg"), acc_range_g=(18, 5, 5, 18, 18),          # Altun 2010, Fig. 2
             people=range(1, 9), activities=range(1, 20), keep=117 * 64)


def dsads_segment(z, a, p, s):
    t = _read(z, "dsads", f"data/a{a:02d}/p{p}/s{s:02d}.txt").decode()
    x = np.array(t.replace("\n", ",").strip(",\r ").split(","), np.float32).reshape(125, 5, 9)
    return x[:, :, :6]


def dsads(p):
    """Person p: (T, 5, 6) and the activity per sample. Every activity gives 117 whole windows of 64 samples (the last 12 samples are dropped),
    so no window mixes two activities, while two-minute runs do cross from one activity to the next."""
    with zipfile.ZipFile(RAW / "dsads" / "dsads.zip") as z:
        X = [np.concatenate([dsads_segment(z, a, p, s) for s in range(1, 61)])[: DSADS["keep"]] for a in DSADS["activities"]]
    return np.concatenate(X), np.repeat(list(DSADS["activities"]), DSADS["keep"])


# ------------------------------------------------------------------------------------------------ HuGaDB v1
# 39 columns in a fixed order: right foot, shin, thigh, left foot, shin, thigh x (acceleration, rotation) x 3 as int16, two muscle sensors,
# activity. Ranges 2 g and 2000 deg/s; 56.35 samples per second on average (paper, section on data collection).
HUGADB = dict(fs=56.35, units=("right foot", "right shin", "right thigh", "left foot", "left shin", "left thigh"), full=(2 * G0, np.deg2rad(2000)))


def hugadb(name):
    """One recording: (T, 6, 6) and the activity per sample."""
    with zipfile.ZipFile(RAW / "hugadb" / "hugadb_v1.zip") as z:
        L = _read(z, "hugadb", name).decode("utf-8", "replace").splitlines()
    i = next(k for k, v in enumerate(L) if not v.startswith("#"))           # column names
    x = np.array([v.split() for v in L[i + 1:] if v.strip()], float)
    if x.shape[1] != 39 or len(L[i].split()) != 39:
        raise ValueError(f"{name}: expected 39 columns")
    s = x[:, :36].reshape(len(x), 6, 2, 3) / 32768.0
    return np.concatenate([s[:, :, 0] * 2 * G0, s[:, :, 1] * np.deg2rad(2000)], -1).astype(np.float32), x[:, 38].astype(int)


def hugadb_labels():
    """{file: (6,) int8} from the authors' tables: 1 = gyroscope listed as corrupted, 0 = listed as OK, -1 = the authors left the cell empty
    (never scored). Files that are not listed are healthy."""
    out = {}
    for row in (RAW / "docs" / "hugadb_repo" / "README.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*\|\s*(HuGaDB_v1_\w+\.txt)\s*\|(.*)", row)       # 141 rows start with a space
        if m is None and re.search(r"HuGaDB_v1_\w+\.txt\s*\|", row):
            raise ValueError(f"row not understood: {row}")
        if m:
            c = [v.strip().lower() for v in m.group(2).split("|")][:6]
            if len(c) != 6 or not set(c) <= {"ok", "corrupted", ""}:
                raise ValueError(f"unexpected row: {row}")
            out["Data/" + m.group(1)] = np.array([{"corrupted": 1, "ok": 0, "": -1}[v] for v in c], np.int8)
    return out


# ------------------------------------------------------------------------------------------------ REALDISP (UCI 305)
# 120 tab-separated columns at 50 Hz: seconds, microseconds, 9 units x (acceleration, rotation, magnetic field, 4 orientation), activity.
# The files do not say which units were displaced (manual and paper: three self-placed; four to seven moved on purpose).
REALDISP = dict(fs=50.0, units=("RLA", "RUA", "BACK", "LUA", "LLA", "RC", "RT", "LT", "LC"))


def realdisp(name, rows=None):
    """One recording: (T, 9, 6) and the activity per sample (0 = none)."""
    import pandas as pd
    cols = [2 + 13 * u + c for u in range(9) for c in range(6)] + [119]
    with zipfile.ZipFile(RAW / "realdisp" / "realdisp.zip") as z, z.open(allowed("realdisp", name)) as f:
        x = pd.read_csv(f, sep="\t", header=None, usecols=cols, dtype=np.float32, nrows=rows).to_numpy()
    return x[:, :54].reshape(len(x), 9, 6), x[:, 54].astype(int)


# ------------------------------------------------------------------------------------------------ LBNL single-duct air handler
# One year per case, one row per minute. Sensors = measured temperatures, flows, pressure; commands, set points and speeds are inputs only.
# OA_CFM is left out: it holds one constant (357730.44) for the whole healthy year, so it is not a live reading. First midnight: row 1380.
LBNL = dict(sensors=("MA_TEMP", "SA_TEMP", "RA_TEMP", "OA_TEMP", "SA_CFM", "RA_CFM", "SA_SP") + tuple(f"ZONE_TEMP_{i}" for i in range(1, 6)),
            inputs=("CHWC_VLV_DM", "OA_DMPR_DM", "RA_DMPR_DM", "SF_SPD_DM", "RF_SPD_DM", "SA_TEMPSPT", "SA_SPSPT"), on="SYS_CTL", first=1380)


def lbnl(name, rows=None):
    """One case: (minutes, sensors + inputs), running (minutes,), time stamps. Order = LBNL['sensors'] + LBNL['inputs']."""
    import pandas as pd
    with zipfile.ZipFile(RAW / "lbnl" / "sdahu.zip") as z, z.open(allowed("lbnl", name)) as f:
        d = pd.read_csv(f, nrows=rows)
    return d[list(LBNL["sensors"] + LBNL["inputs"])].to_numpy(float), d[LBNL["on"]].to_numpy(float) > 0.5, pd.to_datetime(d["Datetime"]).to_numpy()


# ------------------------------------------------------------------------------------------------ 3W (Petrobras), real wells only
def w3(name):
    """One real recording at 1 Hz: (T, V) float, column names, class per sample (NaN = unlabelled), well number."""
    import pyarrow.parquet as pq
    t = pq.read_table(RAW / "3w" / "dataset" / allowed("3w", name)).to_pandas()
    t = t.drop(columns=[c for c in t.columns if c == "timestamp"])
    y = t.pop("class").to_numpy(float)
    t = t.drop(columns=[c for c in t.columns if c == "state"])
    return t.to_numpy(float), tuple(t.columns), y, int(re.search(r"WELL-(\d+)", name).group(1))


# ------------------------------------------------------------------------------------------------ VTaC 1.1 (PhysioNet), annotated part
# One record per alarm: 250 Hz, six minutes, the alarm at minute five (documentation). World = patient record.
VTAC = dict(fs=250, alarm=300.0, channels=("ecg0", "ecg1", "ABP", "PLETH"))
_LEADS = {"I", "II", "III", "V", "MCL", "AVR", "AVL", "AVF"} | {f"V{k}" for k in range(1, 7)}


def vtac_index():
    """Label files only: list of dict(record, event, split, true)."""
    import csv
    d = RAW / "docs" / "vtac"
    read = lambda n: list(csv.DictReader((d / n).read_text(encoding="utf-8").splitlines()))              # noqa: E731
    y = {r["event"]: r["decision"].strip().lower() == "true" for r in read("event_labels.csv")}
    return [dict(record=r["record"], event=r["event"], split=r["split"], true=y[r["event"]]) for r in read("benchmark_data_split.csv")]


def vtac(record, event):
    """The first two ECG leads in the file, arterial pressure, finger pulse (None where missing); samples up to the alarm only."""
    import wfdb
    r = wfdb.rdrecord(str(RAW / "vtac" / allowed("vtac", f"annotated_waveforms/{record}/{event}")))
    if r.fs != VTAC["fs"]:
        raise ValueError(f"{event}: {r.fs} Hz")
    x, names = r.p_signal[: int(VTAC["alarm"] * r.fs)].T, [n.strip().upper() for n in r.sig_name]
    ecg = [v for v, n in zip(x, names) if n in _LEADS][:2]
    one = lambda k: next((v for v, n in zip(x, names) if n == k), None)     # noqa: E731
    out = ecg + [None] * (2 - len(ecg)) + [one("ABP") if one("ABP") is not None else one("ART"), one("PLETH")]
    return [None if v is None or np.isnan(v).all() else np.asarray(v, float) for v in out]


# ------------------------------------------------------------------------------------------------ multi-mode TEP (Reinartz et al. 2021)
# caf/data/get_mmtep.py keeps hours 0 to 60 of 16 runs per mode and fault. Step 3 minutes, 20 samples per hour, fault starts at hour 30.
MMTEP = dict(H=20, onset=30, hours=24, normal=5, train=12, test=4, modes=(2, 3, 4, 5, 6), faults=range(1, 29))


def mmtep(mode, idv):
    """(runs, samples, 53) in engineering units, hours the plant ran after the fault (whole hours, at most 24), and the normal stretch before it."""
    with np.load(RAW / "mmtep" / allowed("mmtep", f"mode{mode}_idv{idv:02d}.npz"), allow_pickle=False) as z:
        X, n = z["X"], z["length"]
    if (X == 0).all(2).any():                                               # a damaged spot in the published file; the downloader now skips such runs
        raise ValueError(f"mode {mode} fault {idv}: rows of zeros, delete the file and run get_mmtep.py again")
    X = X[:, :, 1:].astype(float)
    H, a, b = MMTEP["H"], MMTEP["onset"], MMTEP["normal"]
    live = np.clip((np.minimum(n, X.shape[1]) - a * H - 1) // H, 0, MMTEP["hours"])
    return np.nan_to_num(X[:, a * H: (a + MMTEP["hours"]) * H]), live, X[:, b * H: (b + MMTEP["hours"]) * H]
