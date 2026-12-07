"""X13-R1: the per-sensor shift augmentation trains, and the edge-padded gather is a pure per-sensor delay."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from caf.models import train as tr  # noqa: E402


def test_gather_is_an_edge_padded_delay():
    x = torch.arange(10.0).view(1, 1, 1, 10).repeat(1, 2, 1, 1)
    s = torch.tensor([3, -2]).view(1, 2, 1, 1)
    idx = (torch.arange(10).view(1, 1, 1, 10) - s).clamp(0, 9).expand(1, 2, 1, 10)
    y = torch.gather(x, -1, idx)
    assert y[0, 0, 0].tolist() == [0, 0, 0, 0, 1, 2, 3, 4, 5, 6]       # lag 3, edge-padded
    assert y[0, 1, 0].tolist() == [2, 3, 4, 5, 6, 7, 8, 9, 9, 9]       # lead 2, edge-padded


def test_train_critic_with_sensor_shift_runs():
    rng = np.random.default_rng(0)
    n, M, C, L = 64, 3, 3, 64
    W = rng.normal(size=(n, M, C, L)).astype(np.float32)
    model, _ = tr.train_critic(W, np.ones((n, M), bool), np.zeros(n, int), np.arange(n), 4, seed=0, epochs=1,
                               bs=32, widths=(8, 8, 8, 8), sensor_shift=5)
    assert model is not None
