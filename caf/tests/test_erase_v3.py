"""ERASE v3 decoder identities (plan §5): reduction to v2, e-value validity, erasures."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import synth  # noqa: E402
from caf.decode.erase import decide, erase_v3  # noqa: E402


def _stream(rng, n, T, M, amp=2.0, K=4, rho=0.05):
    z = np.zeros((n, T), int)
    z[:, 0] = rng.integers(K, size=n)
    for t in range(1, T):
        sw = rng.random(n) < rho
        z[:, t] = np.where(sw, (z[:, t - 1] + rng.integers(1, K, size=n)) % K, z[:, t - 1])
    o = amp * np.eye(K)[z][:, :, None, :] + rng.standard_normal((n, T, M, K))
    ll = amp * o
    ll -= ll.max(-1, keepdims=True)
    p = np.exp(ll)
    p /= p.sum(-1, keepdims=True)
    return z, K * p, synth.transition(K, rho)


def test_m1_reduces_to_v2():
    """M = 1 (no syndrome) with beta = 1 - alpha and the quality log-LR equals v2 (CAF per channel)."""
    rng = np.random.default_rng(0)
    cfg = synth.SCENARIOS["S3  M=1 single channel (theory: no escape)"]
    d = synth.generate(200, 40, 4, cfg["amps"], 1.0, 0.04, 0.03, [2, 4, 6], cfg["kappa"], 0.5, False, rng)
    base = 0.1
    v2 = synth.run_methods(d, cfg["amps"], 1.0, 0.04, cfg["kappa"], base,
                           {"ema_lam": 1.0, "brd_ls": 1.0, "brd_lc": 1.0})["CAF (per-channel)"]
    s = np.exp(synth.calibrated_loglik(d, cfg["amps"], 1.0))
    qlr = cfg["kappa"] * d["q"] - 0.5 * cfg["kappa"] ** 2
    v3 = erase_v3(s, synth.transition(4, 0.04), math.log(100), alpha=base, beta=1 - base, q_loglr=qlr)
    assert np.allclose(v3["belief"], v2, atol=1e-9)


def test_threshold_does_not_change_beliefs():
    rng = np.random.default_rng(1)
    z, s, A = _stream(rng, 50, 30, 3)
    b1 = erase_v3(s, A, math.log(10))["belief"]
    b2 = erase_v3(s, A, math.log(1e4))["belief"]
    assert np.allclose(b1, b2)


def test_evalue_mean_one_on_clean_streams():
    """Under the null (all channels clean, model exact) E[e] = 1 for each alternative (T3a premise).
    alpha tiny so the robust filter is the exact filter."""
    rng = np.random.default_rng(2)
    z, s, A = _stream(rng, 4000, 30, 3)
    for alt in ("marg", "own", "mix"):
        le = erase_v3(s, A, 5.0, alpha=1e-9, beta=0.5, alt=alt)["loge"]
        m = np.exp(le[:, 5:]).mean()
        assert abs(m - 1.0) < 0.05, (alt, m)


def test_erased_channel_gives_no_evidence():
    rng = np.random.default_rng(3)
    z, s, A = _stream(rng, 20, 25, 3)
    s[:, 10:15, 1] = 1.0
    le = erase_v3(s, A, 5.0)["loge"]
    assert np.allclose(le[:, 10:15, 1], 0.0)


def test_decide_rungs():
    belief = np.array([[[0.5, 0.5]]] * 4)            # never confident
    sus = np.array([[[0, 0, 0]], [[1, 0, 0]], [[1, 1, 0]], [[0, 0, 0]]], bool)
    code, sensor = decide(belief, sus, 0.9)
    assert code.ravel().tolist() == [3, 1, 2, 3] and sensor[1, 0] == 0
    code2, _ = decide(belief[:2], sus[:2, :, :2], 0.9)  # M = 2: one suspicion cannot be isolated
    assert code2.ravel().tolist() == [3, 2]


def test_cusum_resets_after_alarm():
    """With reset, a long fault raises repeated alarms and Gamma restarts from 0 after each."""
    rng = np.random.default_rng(4)
    z, s, A = _stream(rng, 200, 120, 3, amp=2.0)
    s2 = s.copy()
    s2[:, 20:100, 0] = s[::-1][:, 20:100, 0]            # channel 0 shows another stream (mimic)
    G = erase_v3(s2, A, math.log(100))["Gamma"]
    n_alarms = (G[:, 20:100, 0] >= math.log(100)).sum(1)
    assert np.median(n_alarms) >= 2
    G_nr = erase_v3(s2, A, math.log(100), reset=False)["Gamma"]
    assert (G_nr[:, 99, 0] >= G[:, 99, 0]).all()
