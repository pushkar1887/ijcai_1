"""Sleep-EDF-20 (sleep-cassette subjects 0-19, Kemp et al. 2000) -> 30-s epochs per night.

Channels kept: EEG Fpz-Cz, EEG Pz-Oz, EOG horizontal (100 Hz) and the submental EMG envelope
(stored at 1 Hz in the files; MNE upsamples it, we keep a per-epoch mean as a quality cue).
Stages follow R&K in the files and are mapped to AASM-5: W=0, N1=1, N2=2, N3=3 (S3+S4), REM=4.
'Movement time' epochs are kept with label -2: they are the natural common-mode artifacts used
in X9 (body movement corrupts every head channel at once). Unknown '?' epochs get -1.
Standard trimming (DeepSleepNet practice): keep 30 min of wake before and after the sleep period.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

EPOCH_S = 30
CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal")
STAGE_MAP = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
             "Sleep stage 4": 3, "Sleep stage R": 4, "Movement time": -2, "Sleep stage ?": -1}
STAGES = ("W", "N1", "N2", "N3", "REM")


def find_nights(raw_dir):
    """Pairs (psg_path, hypnogram_path, subject, night) for SC4ssN recordings."""
    psgs = sorted(Path(raw_dir).rglob("SC4*-PSG.edf"))
    out = []
    for p in psgs:
        m = re.match(r"SC4(\d\d)(\d)", p.name)
        subj, night = int(m.group(1)), int(m.group(2))
        hyps = sorted(p.parent.glob(p.name[:6] + "*-Hypnogram.edf"))
        if hyps:
            out.append((p, hyps[0], subj, night))
    return out


def epoch_labels(hyp_path, n_epochs):
    import mne
    ann = mne.read_annotations(hyp_path)
    y = np.full(n_epochs, -1, np.int8)
    for onset, dur, desc in zip(ann.onset, ann.duration, ann.description):
        code = STAGE_MAP.get(desc, -1)
        a = int(round(onset / EPOCH_S))
        b = min(n_epochs, a + int(round(dur / EPOCH_S)))
        y[a:b] = code
    return y


def trim_mask(y, wake_margin_epochs=60):
    sleep = np.flatnonzero((y >= 1) & (y <= 4))
    keep = np.zeros(len(y), bool)
    if len(sleep):
        keep[max(0, sleep[0] - wake_margin_epochs):min(len(y), sleep[-1] + wake_margin_epochs + 1)] = True
    return keep


def load_night(psg_path, hyp_path, with_signals=True):
    """Returns dict: y (n,), keep (n,) trim mask, and if with_signals X (n, 3, 3000) in uV,
    emg (n,) mean EMG envelope per epoch."""
    import mne
    raw = mne.io.read_raw_edf(psg_path, preload=with_signals, verbose="ERROR")
    fs = raw.info["sfreq"]
    n = int(raw.n_times // (fs * EPOCH_S))
    y = epoch_labels(hyp_path, n)
    out = {"y": y, "keep": trim_mask(y), "fs": fs}
    if with_signals:
        spe = int(fs * EPOCH_S)
        sig = raw.get_data(picks=list(CHANNELS))[:, :n * spe] * 1e6             # volts -> uV
        out["X"] = sig.reshape(len(CHANNELS), n, spe).transpose(1, 0, 2).astype(np.float32)
        emg = raw.get_data(picks=["EMG submental"])[0, :n * spe] * 1e6
        out["emg"] = emg.reshape(n, spe).mean(1).astype(np.float32)
    return out
