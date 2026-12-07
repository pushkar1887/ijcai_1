"""LTT (caf/eval/ltt.py): HB p-value sanity, monotone fixed sequence, and the guarantee on i.i.d. data."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from caf.eval import ltt  # noqa: E402


def test_hb_pvalue_behaves():
    assert ltt.hb_pvalue(0.0, 0, 0.1) == 1.0
    assert ltt.hb_pvalue(0.02, 2000, 0.1) < 1e-6           # far below eps with many samples: reject
    assert ltt.hb_pvalue(0.12, 2000, 0.1) > 0.5            # above eps: no evidence
    assert ltt.hb_pvalue(0.05, 50, 0.1) > ltt.hb_pvalue(0.05, 500, 0.1)


def _calibrated(rng, n):
    b = rng.uniform(0.2, 1.0, n)
    return b, rng.random(n) < b                            # P(correct | b) = b


def test_guarantee_on_iid_windows():
    rng = np.random.default_rng(0)
    viol = 0
    for _ in range(200):
        b, c = _calibrated(rng, 4000)
        tau = ltt.ltt_tau(b[:2000], c[:2000])
        r, cov = ltt.selective(b[2000:], c[2000:], tau)
        viol += r > 0.10
    assert viol <= 20                                       # delta = 0.10 over 200 splits


def test_tau_is_reached_and_abstain_when_impossible():
    rng = np.random.default_rng(1)
    b, c = _calibrated(rng, 5000)
    tau = ltt.ltt_tau(b, c)
    assert tau is not None and 0.85 <= tau <= 0.99            # needs E[b | b >= tau] >= 0.9 plus margin
    assert ltt.ltt_tau(b, np.zeros(5000, bool)) is None      # always wrong: abstain
    assert ltt.selective(b, c, None) == (0.0, 0.0)
