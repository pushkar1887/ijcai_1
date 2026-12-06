"""PAMAP2 (Reiss & Stricker 2012) protocol data -> continuous per-subject streams.

File format (subjectXXX.dat, space separated, 54 columns, 100 Hz):
  0 timestamp (s), 1 activityID, 2 heart rate (bpm, ~9 Hz, NaN in between),
  3-19 IMU hand, 20-36 IMU chest, 37-53 IMU ankle. Within an IMU block starting at s:
  s temperature, s+1..s+3 acc +-16 g, s+4..s+6 acc +-6 g, s+7..s+9 gyro, s+10..s+12 mag,
  s+13..s+16 orientation (invalid in this release).
We keep acc +-16 g + gyro = 6 signals per IMU (the +-6 g accelerometer saturates in fast moves).
Wireless packet loss appears as NaN in the IMU columns: these are natural erasures.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FS = 100
IMUS = ("hand", "chest", "ankle")
IMU_START = {"hand": 3, "chest": 20, "ankle": 37}
SIGNALS = ("acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z")
ACTIVITIES = {1: "lying", 2: "sitting", 3: "standing", 4: "walking", 5: "running", 6: "cycling",
              7: "nordic_walking", 12: "ascending_stairs", 13: "descending_stairs",
              16: "vacuum_cleaning", 17: "ironing", 24: "rope_jumping"}
ACT_IDS = sorted(ACTIVITIES)
ACT_INDEX = {a: i for i, a in enumerate(ACT_IDS)}        # activityID -> 0..11; others -> -1
LOCOMOTION = {"walking", "running", "nordic_walking", "ascending_stairs", "descending_stairs",
              "rope_jumping", "cycling"}


def imu_columns(name):
    s = IMU_START[name]
    return [s + 1, s + 2, s + 3, s + 7, s + 8, s + 9]


def find_protocol_files(raw_dir):
    files = sorted(p for p in Path(raw_dir).rglob("subject1*.dat") if "Protocol" in p.parts)
    if not files:
        raise FileNotFoundError(f"no Protocol/subject1*.dat under {raw_dir}")
    return files


def load_subject(path):
    """Returns dict: X (T, 3, 6) float32, y (T,) int8 in 0..11 or -1, hr (T,) float32, t (T,) float64."""
    raw = np.loadtxt(path, dtype=np.float64)
    t, act, hr = raw[:, 0], raw[:, 1].astype(int), raw[:, 2].astype(np.float32)
    X = np.stack([raw[:, imu_columns(n)] for n in IMUS], axis=1).astype(np.float32)
    y = np.array([ACT_INDEX.get(a, -1) for a in act], dtype=np.int8)
    return {"X": X, "y": y, "hr": hr, "t": t}


def window_labels(y, win=256, hop=128, purity=0.8):
    """Label of each window = its activity if >= purity of its samples share it, else -1."""
    starts = np.arange(0, len(y) - win + 1, hop)
    labs = np.full(len(starts), -1, np.int16)
    for i, s in enumerate(starts):
        seg = y[s:s + win]
        vals, cnt = np.unique(seg[seg >= 0], return_counts=True)
        if len(cnt) and cnt.max() >= purity * win:
            labs[i] = vals[cnt.argmax()]
    return starts, labs


def summarize(d):
    """Per-subject facts for the data report."""
    y, X, t = d["y"], d["X"], d["t"]
    dt = np.diff(t)
    trans = int(((y[1:] != y[:-1]) & (y[1:] >= 0) & (y[:-1] >= 0)).sum())
    seg_starts = np.flatnonzero(np.r_[True, y[1:] != y[:-1]])
    acts = [int(v) for v in y[seg_starts] if v >= 0]
    return {
        "samples": int(len(y)),
        "hours": round(len(y) / FS / 3600, 3),
        "median_dt_ms": round(float(np.median(dt)) * 1000, 2),
        "max_gap_s": round(float(dt.max()), 2),
        "seconds_per_activity": {ACTIVITIES[a]: round(float((y == ACT_INDEX[a]).sum()) / FS, 1)
                                 for a in ACT_IDS if (y == ACT_INDEX[a]).any()},
        "transient_fraction": round(float((y < 0).mean()), 3),
        "nan_fraction_per_imu": {n: round(float(np.isnan(X[:, i]).any(-1).mean()), 4)
                                 for i, n in enumerate(IMUS)},
        "activity_segments": len(acts),
        "direct_transitions": trans,
    }
