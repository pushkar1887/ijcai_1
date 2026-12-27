"""E3's detector field (caf/fields/detector.py) on made-up data only."""
import numpy as np

from caf import core
from caf.fields import detector as det
from caf.fields.linear import Linear


def field(seed=0, W=6, M=3):
    g = np.random.default_rng(seed)

    def batch(n, T=10):
        x = g.normal(size=(n, T, M))
        x[..., 2] = x[..., 0] + 0.2 * g.normal(size=(n, T))
        A = np.concatenate([x, np.ones((n, T, 1))], -1)
        return dict(A=A[None], ok=np.ones((n, T), bool), own={"inside": np.abs(g.normal(size=(n, T, M, 1)))})
    data = {w: batch(5) for w in range(W)}
    fd = Linear(data, M, [np.arange(M)[:, None]], [np.arange(M)[:, None]], (), 2, ("between", "inside"), floor={"between": 1e-6, "inside": 0.02})
    return fd, batch


def test_leftover_is_the_detectors_index_after_removal():
    """B3 and B4: the distance of r = z R to the span of sensor m's patterns is the detector's own index after removing m."""
    fd, batch = field()
    b = batch(4)
    for kind in ("pca", "reg"):
        D = det.DetectorField(fd, kind)
        model = D.fit(list(range(6)))
        r = D.errors(model, b)["det"].reshape(-1, len(D.owner))
        S = D.patterns(model)["det"]
        m = model["m"]
        t, c = D.rec._index(m, np.nan_to_num((fd.flat(b) - m["mu"]) / m["sd"]))
        t, c = t.reshape(-1), c.reshape(-1, fd.M)
        for a in range(fd.M):
            U = core.basis(S[[a]])
            left = core.leftovers(r, U, 1)[:, 0]
            assert np.allclose(left ** 2, np.maximum(t - c[:, a], 0), atol=1e-8), kind
        assert np.allclose((r ** 2).sum(1), t)                              # the whole residual is the detector's index


def test_group_fits_and_memo():
    fd, batch = field()
    D = det.DetectorField.__new__(det.DetectorField)
    D.group, D.cache = {0: 0, 1: 0, 2: 1, 3: 1}, {}
    assert D.key([1, 2, 3]) == (2, 3) and D.key([0, 1, 2]) == (0, 1) and D.key([0, 1, 2, 3]) == (0, 1, 2, 3) and D.key([2, 3]) == (2, 3)
    L = det.DetectorField(fd, "reg")
    b = batch(2)
    m = L.fit([0, 1, 2])
    assert L.fit([2, 1, 0]) is m and L.errors(m, b) is L.errors(m, b)


def test_arms_run_and_agree_on_the_fit():
    fd, batch = field(W=8)
    W = list(range(8))
    opt = core.Options(kinds=("det",), windows=(1, 2), wait=1, smax=1, gate=True, clear=0.5, q=0.95, recheck=True, shape="window", qw=0.99,
                       combine="fisher", contrast=False)
    for split in (False, True):
        D = det.DetectorField(fd, "pca")
        raw, v = det.RawDetector(D, W, 1, split), det.VouchAround(D, W, opt, split)
        assert raw.one is (v.v.one.model if split else D.fit(W))           # the arms share the detector's fit
        assert raw.cut(0.1, "own") == 1.0 and raw.cut(0.25, "lim") == core.limit(raw.peaks, 0.25)
        b = batch(3)
        s, u = raw.scores(b), v.scores(b)
        assert s["own"].shape == (3, 10, 3) and list(u) == [v.uses[0]] and u[v.uses[0]].shape == (3, 10, 3)
        assert len(v.peaks) == (4 if split else 8)
