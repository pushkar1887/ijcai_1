"""MIT-BIH Noise Stress Test Database: real ECG noise recordings used as injected artifacts.

Records (Moody, Muldrow & Mark 1984; PhysioNet, ODC-By 1.0):
  em = electrode motion (the hardest: mimics ectopic beats), ma = muscle (EMG), bw = baseline wander.
Each record is 30 min, 2 channels, 360 Hz. Both channels are used as independent noise sources.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

RECORDS = ("em", "ma", "bw")
FS_NATIVE = 360


def find_root(raw_dir):
    hits = sorted(Path(raw_dir).rglob("em.hea"))
    hits = [h for h in hits if "old" not in h.parts]
    if not hits:
        raise FileNotFoundError(f"NSTDB em.hea not found under {raw_dir}")
    return hits[0].parent


def load_noise(raw_dir, fs_out=250):
    """Return {record: 1-D float32 array at fs_out}, with the two channels concatenated."""
    import wfdb
    root = find_root(raw_dir)
    g = np.gcd(int(fs_out), FS_NATIVE)
    bank = {}
    for name in RECORDS:
        rec = wfdb.rdrecord(str(root / name))
        assert rec.fs == FS_NATIVE, rec.fs
        sig = resample_poly(rec.p_signal, int(fs_out) // g, FS_NATIVE // g, axis=0)
        bank[name] = np.concatenate([sig[:, 0], sig[:, 1]]).astype(np.float32)
    return bank
