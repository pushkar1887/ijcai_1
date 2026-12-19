"""VOUCH core: blame a sensor only through relations that hold across worlds.

q      : relation errors of one time window, each divided by its scale (last axis = relations).
U[m]   : orthonormal columns spanning the error patterns that sensor m alone can cause (M, P, r); zero columns allowed.
e_m    : distance from q to span(U[m]) = what stays unexplained if only sensor m is broken.
score_m: (smallest distance left by any OTHER sensor) / (1 + e_m). Only the best sensor can exceed 1, and only if
         nothing else explains the errors. Blame sensor m when score_m > c. Raising c only removes blames, so c can be
         set with a conformal quantile.
"""
from __future__ import annotations

import numpy as np


def distances(q, U):
    """(..., M): distance from q (..., P) to each sensor's pattern space U (M, P, r)."""
    p = np.einsum("...p,mpr->...mr", q, U, optimize=True)
    return np.sqrt(np.maximum((q ** 2).sum(-1)[..., None] - (p ** 2).sum(-1), 0.0))


def scores(q, U):
    """(..., M): vouch score of every sensor."""
    e = distances(q, U)
    if e.shape[-1] == 1:                                             # one sensor: the rival is "nothing is broken"
        return np.sqrt((q ** 2).sum(-1))[..., None] / (1 + e)
    two = np.partition(e, 1, axis=-1)[..., :2]
    first, second = two[..., :1], two[..., 1:]
    rival = np.where(np.arange(e.shape[-1]) == e.argmin(-1)[..., None], second, first)
    return rival / (1 + e)


def hold(s, w):
    """Score that held for the last w extra steps. s (..., T, M); steps without enough history get -inf."""
    if w == 0:
        return s
    out = np.full_like(s, -np.inf)
    out[..., w:, :] = np.lib.stride_tricks.sliding_window_view(s, w + 1, axis=-2).min(-1)
    return out


def limit(worlds, alpha):
    """Smallest c with: a new run of a new world exceeds c with probability <= alpha, if worlds are exchangeable and runs
    are exchangeable inside a world (two-layer conformal quantile). worlds = list of 1-D arrays, one peak score per run."""
    K = len(worlds)
    v = np.concatenate([np.asarray(w, float) for w in worlds])
    p = np.concatenate([np.full(len(w), 1.0 / ((K + 1) * len(w))) for w in worlds])
    o = np.argsort(v, kind="stable")
    v, above = v[o], 1.0 - np.cumsum(p[o])                           # mass strictly above v[i] (ties: last one counts)
    ok = np.flatnonzero(above <= alpha + 1e-9)
    return float(v[ok[0]]) if len(ok) else np.inf


def unit(S):
    """Normalise pattern columns S (M, P, r) whose columns are already orthogonal; zero columns stay zero."""
    n = np.sqrt((S ** 2).sum(1, keepdims=True))
    return np.divide(S, n, out=np.zeros_like(S), where=n > 1e-12)
