"""ERASE building blocks: scaled likelihoods (E1), contaminated pooling (E5), attribution and
the model-based syndrome (E2). Shapes: s (..., M, K), pi (..., M), beliefs (..., K)."""
from __future__ import annotations

import numpy as np


def scaled_likelihood(probs, prior):
    """s(k) = p(k|x) / prior(k), normalised so that sum_k prior(k) s(k) = 1 (hybrid HMM/ANN)."""
    probs = np.asarray(probs, float)
    prior = np.asarray(prior, float)
    s = probs / prior
    return s / (s * prior).sum(-1, keepdims=True)


def pool(s, pi, omega=1.0):
    """Contaminated product e(k) = prod_m [(1 - pi_m) s_m(k) + pi_m]^omega_m."""
    s = np.asarray(s, float)
    pi = np.asarray(pi, float)[..., None]
    omega = np.broadcast_to(np.asarray(omega, float), s.shape[-2:-1])[:, None]
    return np.prod(((1.0 - pi) * s + pi) ** omega, axis=-2)


def poe(s):
    """Product of experts over channels (pool with pi = 0, omega = 1)."""
    return np.prod(np.asarray(s, float), axis=-2)


def attribution(s, pi, beliefs):
    """P(c_m = 1 | evidence) = sum_k b(k) * pi / (pi + (1 - pi) s_m(k))."""
    s = np.asarray(s, float)
    pi = np.asarray(pi, float)[..., None]
    post_c = pi / (pi + (1.0 - pi) * s)
    return (np.asarray(beliefs, float)[..., None, :] * post_c).sum(-1)


def model_syndrome(s, prior):
    """Single-step model-based syndrome per channel: sigma_m = log sum_k post_{-m}(k) s_m(k),
    with post_{-m}(k) proportional to prior(k) prod_{j != m} s_j(k). This is the pointwise mutual
    information between channel m and the others under the latent model (plan P5)."""
    s = np.asarray(s, float)
    logs = np.log(s)
    loo = logs.sum(-2, keepdims=True) - logs + np.log(np.asarray(prior, float))
    loo -= loo.max(-1, keepdims=True)
    post = np.exp(loo)
    post /= post.sum(-1, keepdims=True)
    return np.log((post * s).sum(-1))


# ----------------------------------------------------------------------------- ERASE v3 (plan §5)
EMIT, DEFER_SENSOR, DEFER_INCONSISTENT, DEFER_AMBIGUOUS = 0, 1, 2, 3
DECISIONS = ("EMIT", "DEFER-SENSOR", "DEFER-INCONSISTENT", "DEFER-AMBIGUOUS")


def _sigmoid(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _merge(a, b, w_b):
    """Weighted mean of two e-values in log space, (1 - w_b) e^a + w_b e^b: valid under any dependence.
    w_b = 0.5 keeps the original formula so v3 outputs stay byte-identical."""
    if w_b == 0.5:
        return np.logaddexp(a, b) - np.log(2.0)
    return np.logaddexp(np.log1p(-w_b) + a, np.log(w_b) + b)


def erase_v3(s, A, h, prior=None, alpha=0.02, beta=0.2, q_loglr=None, pi_exo=None, extra_loge=None,
             z_loge_fn=None, alt="own", reset=True, use_z=True, pair_loge=None, explain_away=False,
             extra_weight=0.5):
    """Causal ERASE v3 decode: E2 model-based syndrome, E3 CUSUM alarms, E4 erasure posterior,
    E5 contaminated pooling, E6 HMM filter. Batch-first arrays.

    s          : (n, T, M, K) scaled likelihoods with sum_k prior_k s(k) = 1 (erased step: all ones)
    A          : (K, K) transitions;  h : alarm threshold (CUSUM ARL >= e^h per channel)
    alpha, beta: burst prior per channel, P(clean -> corrupted) and P(corrupted -> clean) per step
    q_loglr    : (n, T, M) log-likelihood ratio of a quality reading, log p(q | c=1) / p(q | c=0)
    pi_exo     : (n, T, M) hard exogenous erasure flags/probabilities (noisy-OR on top)
    extra_loge : (n, T, M) log e-values of other syndromes (critic, Kalman), averaged in e-space
    z_loge_fn  : maps the raw model-based log e-value (n, M) at step t to a calibrated one
    alt        : alternative for channel m: "own" (default, plan T3: an independent copy of the process,
                 i.e. channel m's own-past predictive), "marg" (an independent draw from its marginal,
                 Sum prior*s = 1) or "mix" (both, averaged). Each is a proper density, so exp(-sigma) is an
                 e-value under the null. Only "own" is change-blind: at a real world change a channel is as
                 surprising to its own past as to the joint predictive, so early adopters are not flagged
                 (X2: "marg" costs 6-11 points on changing cells).
    pair_loge  : (n, T, M, M) pairwise log e-values (channel m tested against partner j alone; NaN where
                 undefined). Combined per channel as the MINIMUM over partners (hard-flagged partners left
                 out): min_j e_mj <= e_mj, so it is an e-value, and channel m is suspect only if it disagrees
                 with every partner. A pairwise score is symmetric (T3c), so an average over partners is
                 dominated by the one misaligned pair and flags the clean channels too (X2: pi ~ 0.95 on all
                 three sensors during a one-sensor mimic). At M = 2 the minimum stays symmetric, as T3c says.
                 Treated like extra_loge.
    explain_away: v3.1. A pairwise e-value tests "m OR j is faulty"; feeding it to m's chain as if it were about m
                 alone double-counts it when the partner j may be the culprit (X5 (3,0,1), (2,1,0); a subject whose
                 pairs all disagree). Each pair term is marginalised over the partner's PREDICTED fault probability
                 p_j (known from the past): e' = e / ((1 - p_j) + p_j e). f(e) = e / (1 - p + p e) is increasing and
                 concave with f(1) = 1, so E f(e) <= f(E e) <= 1: e' is still an e-value. Clean partners (p ~ alpha)
                 leave it unchanged up to a per-step cap of log(1/p).
    extra_weight: weight of extra_loge when merged with the pairwise term (weighted e-value mean; 0.5 = v3).
    use_z      : False drops the model-based syndrome (then only extra_loge drives the chain), e.g. to plug
                 another detector into the same decoder
    reset      : restart the CUSUM after each alarm (renewal), so recurring faults raise new alarms and a
                 stale statistic does not block isolation; the ARL bound holds per renewal cycle.

    sigma_t^m = log p(o^m | others now, all past) - log q_alt(o^m), with 'all past' the robust filter's
    predictive. M = 1: no others, sigma = 0 (T2).
    E4 is Shiryaev's posterior of a two-state burst chain c^m (alpha, beta) whose emission likelihood
    ratio is the syndrome e-value times the quality ratio (one chain, ratios multiplied). When channel m
    is predicted from the others, each other channel is discounted by everything observed about it at
    step t (its quality reading and exogenous flags), not only by its past: otherwise, at the onset of a
    common-mode (codeword) fault, trusted-but-corrupt others make the syndrome read "world change" and
    veto the quality evidence (X2 S4: -15 points). With M = 1 there is no syndrome, and with
    beta = 1 - alpha the chain is v2's per-step P(c | q) with base rate alpha.
    The CUSUM drives alarms only (Gamma >= h marks an alarm event; the value is reported before the
    reset); E7 uses pi. Returns dict with belief (n,T,K), Gamma, pi, loge (n,T,M).
    """
    s = np.asarray(s, float)
    n, T, M, K = s.shape
    A = np.asarray(A, float)
    prior = np.full(K, 1.0 / K) if prior is None else np.asarray(prior, float)
    b = np.broadcast_to(prior, (n, K)).copy()
    bo = np.broadcast_to(prior, (n, M, K)).copy()
    G = np.zeros((n, M))
    pi = np.zeros((n, M))
    belief = np.empty((n, T, K))
    Gam, PI, LE = np.empty((n, T, M)), np.empty((n, T, M)), np.empty((n, T, M))
    for t in range(T):
        st = s[:, t]
        pred = b @ A if t > 0 else b
        pred_o = bo @ A if t > 0 else bo
        pi_pred = pi * (1.0 - beta) + (1.0 - pi) * alpha
        lo_now = np.log(pi_pred) - np.log1p(-pi_pred)
        if q_loglr is not None:
            lo_now = lo_now + q_loglr[:, t]
        if M > 1:
            pc = _sigmoid(lo_now)                            # others' contamination given all seen at t
            if pi_exo is not None:
                pc = 1.0 - (1.0 - pc) * (1.0 - pi_exo[:, t])
            c = np.log((1.0 - pc[..., None]) * st + pc[..., None])
            loo = np.log(pred + 1e-300)[:, None, :] + c.sum(1, keepdims=True) - c
            loo -= loo.max(-1, keepdims=True)
            post = np.exp(loo)
            post /= post.sum(-1, keepdims=True)
            joint = np.log((post * st).sum(-1))
            l_marg = -joint
            l_own = np.log((pred_o * st).sum(-1)) - joint
            le = {"marg": l_marg, "own": l_own,
                  "mix": np.logaddexp(l_marg, l_own) - np.log(2.0)}[alt]
        else:
            le = np.zeros((n, M))
        if z_loge_fn is not None:
            le = z_loge_fn(le, t)
        if pair_loge is not None:
            pl = pair_loge[:, t].copy()                        # (n, M, M)
            if pi_exo is not None:                             # hard-flagged partners are not partners
                pl[np.broadcast_to((pi_exo[:, t] >= 0.5)[:, None, :], pl.shape)] = np.nan
            if explain_away:                                   # partner j's predicted state explains the pair
                pj = pi_pred[:, None, :]                       # (n, 1, M): last axis = partner
                with np.errstate(invalid="ignore"):            # NaN diagonal / missing partners stay NaN
                    pl = pl - np.logaddexp(np.log1p(-pj), np.log(pj) + pl)
            allnan = np.isnan(pl).all(-1)
            pe = np.where(allnan, 0.0, np.nanmin(np.where(allnan[..., None], 0.0, pl), axis=-1))
            extra_t = pe if extra_loge is None else _merge(pe, extra_loge[:, t], extra_weight)
        else:
            extra_t = None if extra_loge is None else extra_loge[:, t]
        if not use_z:
            le = np.zeros((n, M)) if extra_t is None else extra_t
        elif extra_t is not None:
            le = np.logaddexp(le, extra_t) - np.log(2.0)
        G = np.maximum(0.0, G + le)
        Gam[:, t] = G
        if reset:
            G = np.where(G >= h, 0.0, G)
        pi = _sigmoid(lo_now + le)
        pi_use = pi if pi_exo is None else 1.0 - (1.0 - pi) * (1.0 - pi_exo[:, t])
        e = np.prod((1.0 - pi_use[..., None]) * st + pi_use[..., None], axis=1)
        post_b = pred * e
        b = post_b / post_b.sum(-1, keepdims=True)
        po = pred_o * st
        bo = po / po.sum(-1, keepdims=True)
        belief[:, t], PI[:, t], LE[:, t] = b, pi_use, le
    return {"belief": belief, "Gamma": Gam, "pi": PI, "loge": LE}


def decide(belief, suspect, tau, M=None):
    """Four-way decision (E7). suspect (n,T,M) bool: channel currently believed faulty (pi >= 0.5).
    Returns (code (n,T), sensor (n,T) or -1). EMIT if max belief >= tau; else DEFER-SENSOR(m*) if exactly
    one channel is suspected and M >= 3; DEFER-INCONSISTENT if a suspicion cannot be isolated (two or
    more channels, or M = 2); else DEFER-AMBIGUOUS."""
    belief, suspect = np.asarray(belief), np.asarray(suspect, bool)
    M = suspect.shape[-1] if M is None else M
    na = suspect.sum(-1)
    code = np.full(na.shape, DEFER_AMBIGUOUS)
    code[na >= 1] = DEFER_INCONSISTENT
    if M >= 3:
        code[na == 1] = DEFER_SENSOR
    code[belief.max(-1) >= tau] = EMIT
    sensor = np.where(code == DEFER_SENSOR, suspect.argmax(-1), -1)
    return code, sensor
