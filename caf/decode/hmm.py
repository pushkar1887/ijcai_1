"""Discrete-state Bayes filter (HMM forward recursion) and transition estimates (plan E6)."""
from __future__ import annotations

import numpy as np


def sticky_transition(K, p_stay):
    """K x K transition matrix that stays with probability p_stay, else moves uniformly."""
    A = np.full((K, K), (1.0 - p_stay) / (K - 1))
    np.fill_diagonal(A, p_stay)
    return A


def transition_from_labels(sequences, K, alpha=1.0):
    """Estimate A from label sequences (negative labels = unknown, skipped) with add-alpha smoothing."""
    C = np.full((K, K), float(alpha))
    for seq in sequences:
        seq = np.asarray(seq)
        a, b = seq[:-1], seq[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(C, (a[ok], b[ok]), 1.0)
    return C / C.sum(1, keepdims=True)


def forward(emis, A, prior=None):
    """Filtered beliefs p(z_t | e_1..t) for emissions emis (..., T, K) >= 0.

    The prediction is b_{t|t-1} = b_{t-1} A. If every emission at a step is zero, the step falls
    back to the prediction (no information) instead of producing NaN.
    """
    emis = np.asarray(emis, float)
    K = emis.shape[-1]
    T = emis.shape[-2]
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)
    out = np.empty_like(emis)
    b = np.broadcast_to(prior, emis.shape[:-2] + (K,)).copy()
    for t in range(T):
        pred = b @ A if t > 0 else b
        post = pred * emis[..., t, :]
        s = post.sum(-1, keepdims=True)
        b = np.where(s > 0, post / np.where(s > 0, s, 1.0), pred)
        out[..., t, :] = b
    return out


def predictive(beliefs, A, prior=None):
    """One-step predictions p(z_t | e_1..t-1) from filtered beliefs (..., T, K)."""
    beliefs = np.asarray(beliefs, float)
    K = beliefs.shape[-1]
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)
    pred = np.empty_like(beliefs)
    pred[..., 0, :] = prior
    pred[..., 1:, :] = beliefs[..., :-1, :] @ A
    return pred
