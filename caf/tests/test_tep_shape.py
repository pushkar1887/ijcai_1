"""The plant's spike and clipping check (caf/fields/tep.py)."""
import numpy as np

from caf.data import faults
from caf.fields import tep


def test_shape_sees_spikes_and_clipping_and_ignores_a_slow_change():
    g = np.random.default_rng(0)
    n = tep.HOURS * tep.H
    x = g.standard_normal((30, n, 4))
    ref = np.diff(x, axis=1).std((0, 1))
    b = np.median(tep.shape(x, ref), (0, 1))
    world = x + np.minimum(np.arange(n) / 200, 1.0)[None, :, None] * 8                  # a real change: slow, large
    q = dict(size="large", seed=1, fs=1.0, a=0, b=n)
    spike = np.stack([faults.apply(r, dict(q, name="spike", h=6.0, win=tep.H)) for r in x])
    clip = np.stack([faults.apply(r, dict(q, name="clip", k=1.5)) for r in x])
    d = {k: (tep.shape(v, ref) - b).mean((0, 1, 2)) for k, v in dict(world=world, spike=spike, clip=clip).items()}
    assert abs(d["world"][0]) < 0.1 and abs(d["world"][1]) < 0.02
    assert d["spike"][0] > 0.7 and d["clip"][1] > 0.04
