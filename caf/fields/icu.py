"""ICU alarms: two ECG leads, arterial pressure, finger pulse. World = patient record, one decision on the last 16 s before the alarm.

Timing: beats in one channel without a partner in the other at this patient's own delay, one relation per direction.
Inside: amplitude, fast power, slow drift, flat share, rail share, level, largest peak, each against the patient's own calm stretch.
Quality: published signal quality indices (kurtosis, skewness, QRS-band and baseline shares of the ECG, beat template correlation), same way.
Copy (R4-A, plan 5.13): does a channel play back its own past; only where every event carries its numbers (caf/exp/icu_copy.py).
Signal work (beats, delays, windows) is that of the failure study, caf/exp/study_icu.py.
"""
from __future__ import annotations

import numpy as np

from caf.fields.linear import root_inverse

CH = ("ecg0", "ecg1", "ABP", "PLETH")
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
NIN, NQ, AGREE = 7, 5, 0.20


def timing(rel, calm):
    """rel (6, 5), calm (w, 6, 5) -> (12,) share of unmatched beats per direction; NaN if the pair did not agree in the calm stretch."""
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.nansum(calm, 0)
        use = (t[:, 0] / t[:, 1] <= AGREE) & (t[:, 2] / t[:, 3] <= AGREE)
        return np.r_[np.where(use, rel[:, 0] / np.maximum(rel[:, 1], 1), np.nan), np.where(use, rel[:, 2] / np.maximum(rel[:, 3], 1), np.nan)]


def rate(rel):
    """Log beat count per channel in a window, NaN if the channel is missing. rel[p, 1] and rel[p, 3] hold the beats of the pair's channels."""
    out = np.full(4, np.nan)
    for p, (i, j) in enumerate(PAIRS):
        for c, v in ((i, rel[p, 1]), (j, rel[p, 3])):
            if np.isfinite(v):
                out[c] = np.log(v + 0.5)
    return out


def calm_stats(v):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = np.nanmedian(v, 0)
        s = np.nanmedian(np.abs(v - m), 0)
    ok = np.isfinite(v).sum(0) >= 4
    return np.where(ok, m, np.nan), np.where(ok, s, np.nan)


class Icu:
    """R: {patient: list of events}, each event dict(rel, ins, calm_rel, calm_in). Every patient is its own reference, so nothing is refitted
    per world except the smallest spread of the inside checks."""
    refit, kinds, M, onesided, common = False, ("timing", "inside", "quality", "joint"), 4, ("timing", "inside", "quality"), ("joint",)

    def __init__(self, events, extra=None):
        self.may, self.floor = {}, {"timing": 0.05, "inside": 0.05, "quality": 0.05}
        self.data = {w: self.batch(e) for w, e in events.items()}
        self.mad = {w: calm_stats(e[0]["calm_in"])[1] for w, e in events.items()}
        if self.data and all("c" in b for b in self.data.values()):        # R4-A: every event carries its copy numbers
            self.kinds, self.onesided = Icu.kinds + ("copy",), Icu.onesided + ("copy",)
            self.floor["copy"] = 0.05

    @staticmethod
    def batch(ev):
        mm = [calm_stats(e["calm_in"]) for e in ev]
        b = dict(t=np.array([timing(e["rel"], e["calm_rel"]) for e in ev])[:, None],
                 d=np.array([np.abs(e["ins"] - m[0]) for e, m in zip(ev, mm)]), s=np.array([m[1] for m in mm]),
                 x=np.array([np.c_[rate(e["rel"]) - np.nanmedian([rate(c) for c in e["calm_rel"]], 0), e["ins"] - m[0]] for e, m in zip(ev, mm)])[:, None])
        if ev and all(e.get("copy") is not None for e in ev):               # copy evidence per channel (4,), NaN where a channel is missing
            b["c"] = np.array([np.asarray(e["copy"], float) for e in ev]).reshape(len(ev), 4)
        return b

    def fit(self, worlds):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            floor = np.nan_to_num(np.nanmedian([self.mad[w] for w in worlds], 0)) + 1e-3
            if getattr(self, "joint_rows", "patient") == "window":         # R5J (plan 5.14): every window a row, every patient the same
                X = [self.flat(self.data[w]) for w in worlds]               # total weight, as the wearable joint relation and B4
                X = [x.reshape(-1, x.shape[-1]) for x in X]
                mu = np.nan_to_num(np.nanmean([np.nanmean(x, 0) for x in X], 0))
                sd = np.nan_to_num(np.sqrt(np.nanmean([np.nanmean((x - mu) ** 2, 0) for x in X], 0))) + 1e-3
                C = 0.0
                for x in X:
                    z = np.nan_to_num((x - mu) / sd)
                    C = C + z.T @ z / len(z)
                return floor, mu, sd, root_inverse(C / len(X), 1e-2)
            x = np.array([np.nanmean(self.flat(self.data[w]), (0, 1)) for w in worlds])                 # one row per patient
            mu, sd = np.nan_to_num(np.nanmean(x, 0)), np.nan_to_num(np.nanstd(x, 0)) + 1e-3
        z = np.nan_to_num((x - mu) / sd)
        return floor, mu, sd, root_inverse(z.T @ z / len(z), 1e-2)

    def errors(self, model, b):
        floor, mu, sd, W = model
        z = b["d"] / (b["s"] + floor)
        out = {"timing": b["t"], "inside": z[..., :NIN].reshape(len(z), 1, -1), "quality": z[..., NIN:].reshape(len(z), 1, -1),
               "joint": np.nan_to_num((self.flat(b) - mu) / sd) @ W}
        if "c" in b:
            out["copy"] = b["c"][:, None, :]
        return out

    def patterns(self, model):
        T, I, Q = np.zeros((4, 12, 6)), np.zeros((4, 4 * NIN, NIN)), np.zeros((4, 4 * NQ, NQ))
        for m in range(4):
            j = [r for r in range(12) if m in PAIRS[r % 6]]
            T[m, j, np.arange(len(j))] = 1.0
            I[m, m * NIN:(m + 1) * NIN] = np.eye(NIN)
            Q[m, m * NQ:(m + 1) * NQ] = np.eye(NQ)
        A = np.stack([model[3][:, self.owner == m] for m in range(4)])
        out = {"timing": T, "inside": I, "quality": Q, "joint": A}
        if "copy" in self.kinds:
            out["copy"] = np.eye(4)[:, :, None]                             # each channel alone moves its own copy number
        return out

    def activity(self, b):
        """(N, 1, 4) for R4-B (core.Options.context): each channel's amplitude against the patient's calm stretch, in calm MADs."""
        return (b["x"][:, 0, :, 1] / (b["s"][:, :, 0] + 1e-3))[:, None, :]

    # ---- what the baselines and the joint relation see: beat rate and inside checks, signed, against the patient's calm stretch.
    # The quality indices stay out: in E0 they helped no method (caf/results/e0/icu_u1.txt), and only their own kind uses them.
    owner = np.repeat(np.arange(4), 1 + NIN)
    col_types, col_res = np.tile(np.arange(1 + NIN), 4), None                # the same number on every channel shares one type (linear.floored)

    @staticmethod
    def flat(b):
        return b["x"][..., :1 + NIN].reshape(len(b["x"]), 1, -1)
