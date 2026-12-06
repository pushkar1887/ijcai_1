"""X8 (TEP): window labels, the one-transmitter injector, a 20-sample flat critic, and the PCA-RBC baseline."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))
import x08_tep as x8  # noqa: E402


def test_labels_onset_rule():
    starts = np.arange(0, 960 - x8.WIN + 1, x8.HOP)
    lab = x8.labels(np.array([0, 7]), starts, 160)
    assert (lab[0] == 0).all()
    assert (lab[1][starts + x8.WIN <= 160] == 0).all()
    assert (lab[1][starts >= 160] == 7).all()
    assert (lab[1][(starts < 160) & (starts + x8.WIN > 160)] == -1).all()


def test_apply_fault_touches_one_transmitter_only():
    rng = np.random.default_rng(0)
    G = rng.normal(size=(960, x8.M, x8.CMAX)).astype(np.float32)
    for fam in x8.FAMILIES:
        f = dict(family=fam, group=2, channel=x8.MEAS[2][1], start=300, end=420, k=3.0, sign=-1.0, seed=5)
        Gf, mask = x8.apply_fault(G, f)
        diff = Gf != G
        assert diff[:, 2, f["channel"]].any()
        diff[:, 2, f["channel"]] = False
        assert not diff.any(), fam                           # nothing else changed
        assert mask[300:420, 2].all() and mask.sum() == 120
        if fam == "bias":
            assert np.allclose(Gf[300:420, 2, f["channel"]] - G[300:420, 2, f["channel"]], -3.0)
        if fam == "stuck":
            assert np.all(Gf[300:420, 2, f["channel"]] == G[299, 2, f["channel"]])
    assert all(x8.tep.VARS[x8.GI[m][c]].startswith("xmeas") for m in range(x8.M) for c in x8.MEAS[m])


def test_flat_critic_accepts_20_samples():
    import torch
    from caf.models.nets import Critic, Encoder
    assert Encoder(6, pool="flat", L=256).proj.in_features == 128 * 16       # X3-X7 models unchanged
    c = Critic([x8.CMAX] * x8.M, L=x8.WIN)
    x = torch.zeros(4, x8.CMAX, x8.WIN)
    E = c.embed([x] * x8.M)
    assert E.shape == (4, x8.M, 128)


def test_rbc_blames_the_biased_group():
    rng = np.random.default_rng(1)
    n, p = 4000, len(x8.tep.VARS)
    Lz = rng.normal(size=(5, p))
    X = (rng.normal(size=(n, 5)) @ Lz + 0.3 * rng.normal(size=(n, p))).astype(np.float32)
    pca = x8.fit_pca(X[None])
    _, _, rbc0 = x8.pca_stats(pca, X[None])
    q = np.quantile(rbc0[0], 0.999, axis=0)
    hits = 0
    for m in range(x8.M):
        x = X[:50].copy()
        v = x8.GI[m][0]
        x[:, v] += 6.0 * X[:, v].std()
        _, spe, rbc = x8.pca_stats(pca, x[None])
        hits += int(((rbc[0] / q).argmax(-1) == m).mean() > 0.8)
    assert hits == x8.M
