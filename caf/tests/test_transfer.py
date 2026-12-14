import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'exp'))
import transfer_models as tm
from transfer_eval import groups, index_at
from transfer_tep import GAUGES


def test_graph_no_target_leak_or_cross_node_in_self():
    x = torch.randn(4, 10, 52)
    for k in [0, 15]:
        net = tm.GraphForecast(52, k).eval()
        y = net(x)[0]
        other = x.clone()
        other[:, -1] += 10
        torch.testing.assert_close(net(other)[0], y)
        if not k:
            other[:, :-1, 0] += 10
            torch.testing.assert_close(net(other)[0][:, 1:], y[:, 1:])


def test_time_alignment_and_group_partition():
    x = np.arange(2*28*52, dtype='f').reshape(2, 28, 52)
    seq = tm.batches(x, 'cpu').numpy().reshape(2, 12, 10, 52)
    np.testing.assert_equal(seq[:, :, -1], x[:, 16:])
    np.testing.assert_equal(seq[:, :, 0], x[:, 7:19])
    assert sorted(sum(GAUGES, [])) == list(range(41))
    assert groups(x[..., :41]).shape == (2, 28, 6)


def test_gaussian_residual_and_pca_reconstruction():
    x = np.random.default_rng(11).normal(size=(5, 30, 8))
    mats = tm.classical(x)
    cov = np.cov(x.reshape(-1, 8), rowvar=False) + np.eye(8)*1e-3
    for i in range(8):
        other = np.arange(8) != i
        beta = np.linalg.solve(cov[other][:, other], cov[other, i])
        np.testing.assert_allclose(x @ mats['conditional'][:, i],
                                   x[..., i] - x[..., other] @ beta, atol=1e-6)
    col = mats['pca'][:, 0]
    np.testing.assert_allclose(col @ col, 1, atol=1e-5)


def test_no_unattainable_threshold():
    assert index_at(np.array([.03, .01, .02, .005]), .01) == 3
    with np.testing.assert_raises(ValueError):
        index_at(np.array([.03, .01]), .005)
