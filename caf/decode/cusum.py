"""Sequential alarms on per-step log e-values (plan E3).

cusum      : W_t = max(0, W_{t-1} + incr_t), alarm when W_t >= h.
sr_log     : log of the Shiryaev-Roberts statistic R_t = (R_{t-1} + 1) e_t.
If E[e_t | past] <= 1 under H0, R_t - t is a (super)martingale, so the SR alarm time has
expectation >= e^h (Pollak), and CUSUM (log of a max over start times <= log of the SR sum)
alarms no earlier than SR: ARL_CUSUM >= e^h with no independence assumption (plan T3a).
Arrays are time-first: (T,) or (T, ...).
"""
from __future__ import annotations

import numpy as np


def cusum(incr):
    incr = np.asarray(incr, float)
    W = np.empty_like(incr)
    w = np.zeros(incr.shape[1:])
    for t in range(len(incr)):
        w = np.maximum(0.0, w + incr[t])
        W[t] = w
    return W


def sr_log(log_e):
    log_e = np.asarray(log_e, float)
    out = np.empty_like(log_e)
    r = np.full(log_e.shape[1:], -np.inf)
    for t in range(len(log_e)):
        r = log_e[t] + np.logaddexp(r, 0.0)
        out[t] = r
    return out


def first_alarm(stat, h):
    """Index of the first step with stat >= h along axis 0, or -1 if it never alarms."""
    hit = np.asarray(stat) >= h
    idx = hit.argmax(0)
    return np.where(hit.any(0), idx, -1)
