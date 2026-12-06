"""Decoder identities and guarantees (plan X0 step 6)."""
import itertools
import math

import numpy as np
import pytest

from caf.decode import cusum, erase, hmm, kalman


def test_pool_pi0_equals_poe_and_same_filter():
    rng = np.random.default_rng(0)
    K, M, T = 4, 3, 50
    prior = np.full(K, 1 / K)
    s = erase.scaled_likelihood(rng.dirichlet(np.ones(K), size=(T, M)), prior)
    e0 = erase.pool(s, np.zeros((T, M)))
    assert np.allclose(e0, erase.poe(s))
    A = hmm.sticky_transition(K, 0.9)
    assert np.allclose(hmm.forward(e0, A), hmm.forward(erase.poe(s), A))


def test_pool_pi1_ignores_that_channel():
    rng = np.random.default_rng(1)
    K, M = 5, 3
    s = rng.random((10, M, K)) + 0.1
    pi = np.zeros((10, M))
    pi[:, 0] = 1.0
    assert np.allclose(erase.pool(s, pi), erase.poe(s[:, 1:]))


def test_scaled_likelihood_normalisation():
    rng = np.random.default_rng(2)
    prior = rng.dirichlet(np.ones(6))
    s = erase.scaled_likelihood(rng.dirichlet(np.ones(6), size=20), prior)
    assert np.allclose((s * prior).sum(-1), 1.0)


def test_hmm_forward_matches_brute_force():
    rng = np.random.default_rng(3)
    K, T = 2, 4
    A = rng.dirichlet(np.ones(K), size=K)
    prior = rng.dirichlet(np.ones(K))
    emis = rng.random((T, K)) + 0.05
    fil = hmm.forward(emis, A, prior)
    for t in range(T):
        w = np.zeros(K)
        for path in itertools.product(range(K), repeat=t + 1):
            p = prior[path[0]] * emis[0, path[0]]
            for i in range(1, t + 1):
                p *= A[path[i - 1], path[i]] * emis[i, path[i]]
            w[path[-1]] += p
        assert np.allclose(fil[t], w / w.sum())


def test_model_syndrome_is_symmetric_for_two_channels():
    """T3c: with M = 2 the PMI syndrome is identical for both channels, so it cannot isolate."""
    rng = np.random.default_rng(4)
    K = 4
    prior = np.full(K, 1 / K)
    s = erase.scaled_likelihood(rng.dirichlet(np.ones(K), size=(100, 2)), prior)
    sig = erase.model_syndrome(s, prior)
    assert np.allclose(sig[:, 0], sig[:, 1])


def _batch_posterior(Y, F, Q, H, R, m0, P0):
    """Exact Gaussian posterior of x_{T-1} given y_0..y_{T-1} by building the joint law."""
    T, d, p = len(Y), len(m0), H.shape[0]
    # noise vector z = [x_{-1}, w_0..w_{T-1}, v_0..v_{T-1}]
    nz = d + T * d + T * p
    Lx = np.zeros((T, d, nz))      # x_t = Lx[t] z (+ mean)
    mean_x = np.zeros((T, d))
    for t in range(T):
        Ft1 = np.linalg.matrix_power(F, t + 1)
        Lx[t, :, :d] = Ft1
        mean_x[t] = Ft1 @ m0
        for s_ in range(t + 1):
            Lx[t, :, d + s_ * d: d + (s_ + 1) * d] = np.linalg.matrix_power(F, t - s_)
    Ly = np.einsum("pd,tdn->tpn", H, Lx)
    for t in range(T):
        Ly[t, :, d + T * d + t * p: d + T * d + (t + 1) * p] += np.eye(p)
    Sz = np.zeros((nz, nz))
    Sz[:d, :d] = P0
    for t in range(T):
        Sz[d + t * d: d + (t + 1) * d, d + t * d: d + (t + 1) * d] = Q
        Sz[d + T * d + t * p: d + T * d + (t + 1) * p, d + T * d + t * p: d + T * d + (t + 1) * p] = R
    LyF = Ly.reshape(T * p, nz)
    Syy = LyF @ Sz @ LyF.T
    Sxy = Lx[-1] @ Sz @ LyF.T
    mean_y = (mean_x @ H.T).reshape(-1)
    gain = Sxy @ np.linalg.inv(Syy)
    mean = mean_x[-1] + gain @ (Y.reshape(-1) - mean_y)
    cov = Lx[-1] @ Sz @ Lx[-1].T - gain @ Sxy.T
    return mean, cov


def test_kalman_matches_closed_form_posterior():
    rng = np.random.default_rng(5)
    F = np.array([[1.0, 0.1], [0.0, 0.95]])
    Q = np.diag([0.02, 0.05])
    H = np.array([[1.0, 0.0], [0.5, 1.0]])
    R = np.diag([0.3, 0.2])
    m0, P0 = np.array([0.5, -0.2]), np.eye(2)
    T = 7
    x, Y = m0.copy(), []
    for _ in range(T):
        x = F @ x + rng.multivariate_normal(np.zeros(2), Q)
        Y.append(H @ x + rng.multivariate_normal(np.zeros(2), R))
    Y = np.array(Y)
    means, covs, _, _ = kalman.kalman_filter(Y, F, Q, H, R, m0, P0)
    mb, cb = _batch_posterior(Y, F, Q, H, R, m0, P0)
    assert np.allclose(means[-1], mb, atol=1e-9)
    assert np.allclose(covs[-1], cb, atol=1e-9)


def test_kalman_missing_measurement_is_skipped():
    F, Q, H, R = [[0.9]], [[0.1]], [[1.0]], [[0.5]]
    Y = np.array([0.3, np.nan, -0.2, 0.8])
    means, covs, pm, pc = kalman.kalman_filter(Y, F, Q, H, R, [0.0], [[1.0]])
    assert np.allclose(means[1], pm[1]) and np.allclose(covs[1], pc[1])


def test_loo_kalman_full_filter_agrees_with_general_filter():
    """The null filter inside the syndrome must equal the general Kalman filter with H = 1."""
    rng = np.random.default_rng(6)
    T, M, phi, q, v = 60, 3, 0.9, 0.19, np.array([0.2, 0.3, 0.25])
    u = np.zeros(T)
    for t in range(1, T):
        u[t] = phi * u[t - 1] + math.sqrt(q) * rng.standard_normal()
    Y = u[:, None] + rng.standard_normal((T, M)) * np.sqrt(v)
    Y[10, 1] = np.nan
    sig = kalman.loo_syndrome_scalar(Y, phi, q, v)
    assert sig[10, 1] == 0.0 and np.isfinite(sig).all()
    # phi = 0 reduces to the static same-time syndrome (plan Part C3)
    sig0 = kalman.loo_syndrome_scalar(Y[:, :], 0.0, 1.0, v)
    ys, vs = Y[20], v
    prec = 1.0 + (1 / vs[1] + 1 / vs[2])
    mean = (ys[1] / vs[1] + ys[2] / vs[2]) / prec
    lnorm = lambda x, m_, s2: -0.5 * np.log(2 * np.pi * s2) - 0.5 * (x - m_) ** 2 / s2
    assert np.isclose(sig0[20, 0], lnorm(ys[0], mean, 1 / prec + vs[0]) - lnorm(ys[0], 0.0, 1.0 + vs[0]))


def test_loo_kalman_evalues_have_mean_one_under_null():
    rng = np.random.default_rng(7)
    n, T, M, phi = 400, 200, 3, 0.95
    q, v = 1 - phi ** 2, 0.25
    vals = []
    for _ in range(n):
        u = np.zeros(T)
        u[0] = rng.standard_normal()
        for t in range(1, T):
            u[t] = phi * u[t - 1] + math.sqrt(q) * rng.standard_normal()
        Y = u[:, None] + math.sqrt(v) * rng.standard_normal((T, M))
        vals.append(np.exp(-kalman.loo_syndrome_scalar(Y, phi, q, v)))
    mean = np.mean(vals)
    assert abs(mean - 1.0) < 0.05


def test_cusum_arl_at_least_e_to_the_h_and_sr_alarms_first():
    rng = np.random.default_rng(8)
    n, Tmax, mu, h = 3000, 4000, 0.5, math.log(20)
    y = rng.standard_normal((Tmax, n))
    incr = mu * y - mu ** 2 / 2                     # log LR of N(mu,1) vs N(0,1) under H0: E[e] = 1
    a_c = cusum.first_alarm(cusum.cusum(incr), h)
    a_s = cusum.first_alarm(cusum.sr_log(incr), h)
    rl = np.where(a_c < 0, Tmax, a_c + 1)
    assert rl.mean() >= math.exp(h)
    both = (a_c >= 0) & (a_s >= 0)
    assert np.all(a_c[both] >= a_s[both])
