"""Learn-then-Test selective-risk control (Angelopoulos, Bates, Candès, Jordan & Lei 2021) for the E7 EMIT threshold.

EMIT a window iff its max belief >= tau. For each tau on a grid, tested in a fixed sequence from the most
conservative (high tau) downwards, H0(tau): selective risk (error rate among emitted windows) > eps is tested with the
Hoeffding-Bentkus p-value (Bates, Angelopoulos, Lei, Malik & Jordan 2021) on the emitted calibration windows. H0 is
rejected while p <= delta; tau_hat = the lowest tau rejected (largest coverage), or None (abstain everywhere).
Guarantee (i.i.d. windows): P(selective risk(tau_hat) > eps) <= delta.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

GRID = tuple(round(x, 2) for x in np.arange(0.99, 0.295, -0.01))


def hb_pvalue(rhat, n, eps):
    """Hoeffding-Bentkus p-value for H0: mean loss >= eps, losses in [0, 1], empirical mean rhat over n samples."""
    if n <= 0:
        return 1.0
    a = min(rhat, eps)

    def h1(x, y):
        out = (1 - x) * math.log((1 - x) / (1 - y))
        return out + (x * math.log(x / y) if x > 0 else 0.0)
    p_h = math.exp(-n * h1(a, eps))
    p_b = math.e * binom.cdf(math.ceil(n * rhat), n, eps)
    return float(min(p_h, p_b, 1.0))


def ltt_tau(maxb, correct, eps=0.10, delta=0.10, grid=GRID):
    """Fixed-sequence LTT over a descending tau grid. maxb (n,) max belief; correct (n,) bool."""
    maxb, correct = np.asarray(maxb, float), np.asarray(correct, bool)
    tau_hat = None
    for tau in grid:
        emit = maxb >= tau
        n = int(emit.sum())
        rhat = float(1.0 - correct[emit].mean()) if n else 0.0
        if hb_pvalue(rhat, n, eps) <= delta:
            tau_hat = tau
        else:
            break
    return tau_hat


def selective(maxb, correct, tau):
    """(selective risk, coverage) at tau; risk 0 and coverage 0 when nothing is emitted (tau None = abstain)."""
    maxb, correct = np.asarray(maxb, float), np.asarray(correct, bool)
    if tau is None:
        return 0.0, 0.0
    emit = maxb >= tau
    n = int(emit.sum())
    return (float(1.0 - correct[emit].mean()) if n else 0.0), n / max(len(maxb), 1)
