"""E4 (plan 10): the draws of K training worlds and the values of K, without data."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]

import e4  # noqa: E402


def test_values_of_k():
    assert e4.ks("dsads", 7) == [5]
    assert e4.ks("realdisp", 16) == [5, 10]
    assert e4.ks("plant", 21) == [5, 10, 20]
    assert e4.ks("cinc", 236) == [5, 10, 20, 50, 100]
    assert e4.ks("vtac", 30) == [5, 10]


def test_draws_are_fixed_subsets():
    tr = list(range(100, 121))
    a, b = e4.draw("plant", 2, 0, 10, 1, tr), e4.draw("plant", 2, 0, 10, 1, tr)
    assert a == b and len(a) == 10 and len(set(a)) == 10 and set(a) <= set(tr)
    assert a == sorted(a)                                                   # the fold's order is kept
    assert e4.draw("plant", 2, 0, 10, 2, tr) != a                           # another draw, other worlds
    icu = e4.draw("cinc", 0, 3, 20, 0, list(range(236)))
    assert len(icu) == 40 and len(set(icu)) == 40                           # 2K records: K fit, K set the limit


def test_jobs():
    assert len(e4.jobs("dsads", "act")) == 8 and e4.jobs("plant", "act") == []


def test_locked():
    """E4L: the locked sets' values of K, their jobs (E1R's folds) and their own seeds, apart from E4's seven sets."""
    assert e4.ks("luo", 27) == [5, 10, 20] and e4.ks("hydraulic", 30) == [5, 10, 20]
    assert e4.ks("vitaldb", 299) == [5, 10, 20, 50, 100]
    assert len(e4.jobs("luo")) == 10 and len(e4.jobs("hydraulic")) == 6 and e4.jobs("vitaldb") == [("vitaldb", "k", 0, 0)]
    assert all(e4.ALPHA[d] == 0.10 for d in e4.LOCKED)
    tr = list(range(30))
    assert e4.draw("hydraulic", 0, 0, 10, 0, tr) != e4.draw("plant", 0, 0, 10, 0, tr)
