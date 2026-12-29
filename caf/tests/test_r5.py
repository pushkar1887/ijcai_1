"""Round 5 (plan 5.14) on made-up data only: E3's boundary fix, the copy branch (R5C), the ICU joint relation on windows (R5J), and the
wrapper with VOUCH's checks. Every default keeps VOUCH-3 and E3 as they were."""
from types import SimpleNamespace

import numpy as np

from caf import core
from caf.fields import detector as det
from caf.fields.icu import Icu
from test_detector import field


def _opt(**k):
    return core.Options(**(dict(kinds=("det",), windows=(1, 2), wait=1, smax=1, gate=True, clear=0.5, q=0.95, recheck=True, shape="window",
                                qw=0.99, combine="fisher", contrast=False) | k))


def test_boundary_rule_only_for_linear_detectors():
    """Step 0a: B3 and B4 keep the between relations' boundary rule; B5 and B6 (each signal's own error) are never restricted by it."""
    fd, _ = field()
    mask = np.array([True, False, True])
    fd.may = {"between": mask}
    assert np.array_equal(det.DetectorField(fd, "pca").may["det"], mask)
    assert np.array_equal(det.DetectorField(fd, "reg").may["det"], mask)
    fd.raw_owner = np.array([0, 1, 2, -1])
    for d in ("ae", "gdn"):
        assert det.DetectorField(fd, d).may == {}


def test_copy_branch():
    """R5C: with a branch, the score is the larger of the two sums; without one, every part adds up as before (VOUCH-3)."""
    P = lambda k: SimpleNamespace(kind=k, w=1.0, evidence=lambda r: r)  # noqa: E731
    parts = [P("between"), P("inside"), P("copy"), P("copy")]
    g = np.random.default_rng(0)
    raws = [g.uniform(0, 3, (5, 4)) for _ in parts]
    plain = core.combine(parts, raws, core.Options(combine="fisher"))
    assert np.allclose(plain, sum(raws))
    br = core.combine(parts, raws, core.Options(combine="fisher", branch=("copy",)))
    assert np.allclose(br, np.maximum(raws[0] + raws[1], raws[2] + raws[3]))
    assert core.Options().branch == ()


def _icu_like(rows):
    g = np.random.default_rng(1)
    data = {w: dict(x=g.normal(size=(n, 1, 5)) + w) for w, n in enumerate(rows)}
    return SimpleNamespace(data=data, mad={w: np.ones(5) for w in data}, flat=lambda b: b["x"])


def test_icu_joint_on_windows():
    """R5J: the default is one row per patient (VOUCH-3); with one window per patient both give the same fit; with more they differ."""
    f = _icu_like([1, 1, 1, 1, 1, 1])
    a = Icu.fit(f, list(f.data))
    f.joint_rows = "patient"
    b = Icu.fit(f, list(f.data))
    f.joint_rows = "window"
    c = Icu.fit(f, list(f.data))
    for x, y, z in zip(a, b, c):
        assert np.array_equal(x, y) and np.allclose(x, z)
    f = _icu_like([1, 4, 2, 6, 3, 5])
    p = Icu.fit(f, list(f.data))
    f.joint_rows = "window"
    w = Icu.fit(f, list(f.data))
    assert not np.allclose(p[3], w[3])


def test_with_no_checks_is_the_wrapper_itself():
    """The wrapper with no extra kind gives exactly E3's VOUCH around the detector; with the checks it runs on both kinds."""
    fd, batch = field(W=8)
    W, b = list(range(8)), batch(3)
    base = det.FitCache(fd)
    assert base.fit([2, 1, 0]) is base.fit([0, 1, 2]) and base.data is fd.data
    for split in (False, True):
        for d in ("pca", "reg"):
            D = det.DetectorField(fd, d)
            u0 = det.VouchAround(D, W, _opt(), split).scores(b)
            C0 = det.WithChecks(det.DetectorField(fd, d), (), base)
            u1 = det.VouchAround(C0, W, _opt(), split).scores(b)
            assert list(u0) == list(u1) and all(np.array_equal(u0[k], u1[k]) for k in u0)
            C = det.WithChecks(det.DetectorField(fd, d), ("inside",), base)
            assert C.kinds == ("det", "inside") and "inside" in C.onesided and C.floor["inside"] == 0.02
            u2 = det.VouchAround(C, W, _opt(kinds=("det", "inside")), split).scores(b)
            assert u2[next(iter(u2))].shape == (3, 10, 3)


def test_with_checks_refuses_a_missing_kind():
    fd, _ = field()
    try:
        det.WithChecks(det.DetectorField(fd, "pca"), ("copy",))
    except ValueError as e:
        assert "copy" in str(e)
    else:
        raise AssertionError("a kind the base field lacks must be refused")
