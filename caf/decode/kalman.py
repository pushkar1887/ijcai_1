"""Kalman filters (plan §5.3): a general linear-Gaussian filter with missing-data handling, and
the leave-one-channel-out Kalman syndrome (E2b) for a smooth physical latent shared by M channels.

Why the syndrome needs a Kalman filter: the anytime-valid guarantee (T3a) requires the EXACT
predictive of channel m given the whole past and the other channels now. For a linear-Gaussian
latent, that predictive is the Kalman filter's (plan §6.4, Part C3).
"""
from __future__ import annotations

import numpy as np


def kalman_filter(Y, F, Q, H, R, m0, P0):
    """x_t = F x_{t-1} + w (cov Q);  y_t = H x_t + v (cov R).  (m0, P0) is the law of x_{-1},
    so the first step predicts once before using y_0. NaN entries of y_t are skipped (erasures).

    Returns (means (T, d), covs (T, d, d), pred_means (T, d), pred_covs (T, d, d)).
    Covariance updates use the Joseph form for numerical stability.
    """
    Y = np.asarray(Y, float)
    if Y.ndim == 1:                      # (T,) means one measurement per step
        Y = Y[:, None]
    F, Q, H, R = (np.atleast_2d(np.asarray(a, float)) for a in (F, Q, H, R))
    m = np.asarray(m0, float).reshape(-1)
    P = np.atleast_2d(np.asarray(P0, float))
    T, d = len(Y), len(m)
    means, covs = np.empty((T, d)), np.empty((T, d, d))
    pm, pc = np.empty((T, d)), np.empty((T, d, d))
    I = np.eye(d)
    for t in range(T):
        m = F @ m
        P = F @ P @ F.T + Q
        pm[t], pc[t] = m, P
        y = Y[t]
        obs = ~np.isnan(y)
        if obs.any():
            Ht, Rt = H[obs], R[np.ix_(obs, obs)]
            S = Ht @ P @ Ht.T + Rt
            K = np.linalg.solve(S.T, (P @ Ht.T).T).T
            m = m + K @ (y[obs] - Ht @ m)
            A = I - K @ Ht
            P = A @ P @ A.T + K @ Rt @ K.T
        means[t], covs[t] = m, P
    return means, covs, pm, pc


def _lognorm(x, mean, var):
    return -0.5 * np.log(2.0 * np.pi * var) - 0.5 * (x - mean) ** 2 / var


def loo_syndrome_scalar(Y, phi, q, v, m0=0.0, P0=None):
    """Leave-one-channel-out Kalman syndrome for a scalar AR(1) latent seen by M channels.

    Model (null, all channels clean): u_t = phi u_{t-1} + w_t, w ~ N(0, q);  y_t^m = u_t + e^m_t,
    e^m ~ N(0, v_m). For each channel m and step t:
      sigma_t^m = log N(y_t^m; pred from ALL past + OTHER channels now)
                - log N(y_t^m; pred from channel m's OWN past only)      (independent-mimic alternative)
    exp(-sigma) is then an exact e-value under the null for any law of the past (T3a).
    Missing values (NaN) give sigma = 0 (no evidence) and are skipped by both filters.

    Y : (T, M) measurements;  v : scalar or (M,) noise variances.  Returns sigma (T, M).
    """
    Y = np.asarray(Y, float)
    T, M = Y.shape
    v = np.broadcast_to(np.asarray(v, float), (M,)).astype(float)
    if P0 is None:
        P0 = q / (1.0 - phi ** 2) if abs(phi) < 1 else 1e6
    m, P = float(m0), float(P0)                       # full (null) filter, posterior at t-1
    mo, Po = np.full(M, float(m0)), np.full(M, float(P0))   # each channel's own filter
    sig = np.zeros((T, M))
    for t in range(T):
        m_pr, P_pr = phi * m, phi ** 2 * P + q
        mo_pr, Po_pr = phi * mo, phi ** 2 * Po + q
        y = Y[t]
        obs = ~np.isnan(y)
        yz = np.where(obs, y, 0.0)
        prec_j = np.where(obs, 1.0 / v, 0.0)
        info_j = yz * prec_j
        # leave-one-out posterior of u_t: all past + every observed channel except m
        prec_o = 1.0 / P_pr + prec_j.sum() - prec_j
        mean_o = (m_pr / P_pr + info_j.sum() - info_j) / prec_o
        null = _lognorm(yz, mean_o, 1.0 / prec_o + v)
        alt = _lognorm(yz, mo_pr, Po_pr + v)
        sig[t] = np.where(obs, null - alt, 0.0)
        # updates
        P = 1.0 / (1.0 / P_pr + prec_j.sum())
        m = P * (m_pr / P_pr + info_j.sum())
        Po = np.where(obs, 1.0 / (1.0 / Po_pr + prec_j), Po_pr)
        mo = np.where(obs, Po * (mo_pr / Po_pr + info_j), mo_pr)
    return sig
