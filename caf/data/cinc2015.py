"""PhysioNet/CinC Challenge 2015 (false ICU arrhythmia alarms), training set (750 records).

Each record: 2 ECG leads + ABP and/or PPG ('PLETH'), sometimes RESP, at 250 Hz. The header
comments carry the alarm type and whether it was true or false (expert-labelled). Records
ending in 's' stop at the alarm (real-time setting); 'l' records add 30 s after the alarm.

For ERASE the two ECG leads share electrodes, so they are NOT independent witnesses (a lead-off
can hit both); the pulsatile channels (ABP, PLETH) are physically independent sensors.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

PULSE = ("ABP", "PLETH")
NON_ECG = ("ABP", "PLETH", "RESP")
ALARM_SECONDS = 300            # the alarm sounds at 5:00 (check per record in X6)


def training_dir(raw_dir):
    hits = sorted(Path(raw_dir).rglob("training/RECORDS"))
    if not hits:
        raise FileNotFoundError(f"training/RECORDS not found under {raw_dir}")
    return hits[0].parent


def load_record(raw_dir, name, until_alarm=True):
    """Returns dict: fs, ecg {lead: x}, pulse {name: x}, resp (or None), alarm, true_alarm."""
    import wfdb
    rec = wfdb.rdrecord(str(training_dir(raw_dir) / name))
    sig = rec.p_signal.astype(np.float32)
    if until_alarm:
        sig = sig[: int(ALARM_SECONDS * rec.fs)]
    chans = {n: sig[:, i] for i, n in enumerate(rec.sig_name)}
    com = [c.strip() for c in (rec.comments or [])]
    truth = 1 if any("true" in c.lower() for c in com) else 0 if any("false" in c.lower() for c in com) else None
    return {
        "fs": rec.fs,
        "ecg": {n: x for n, x in chans.items() if n not in NON_ECG},
        "pulse": {n: x for n, x in chans.items() if n in PULSE},
        "resp": chans.get("RESP"),
        "alarm": com[0] if com else None,
        "true_alarm": truth,
    }
