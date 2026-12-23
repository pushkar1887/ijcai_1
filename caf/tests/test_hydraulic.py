"""Hydraulic loader (UCI 447) on a tiny fake zip in the real format (tab-separated, one cycle per row, LF, no header; made-up numbers).
No real sensor file is opened here; the one real-data test reads the labels only."""
import zipfile

import numpy as np
import pytest

from caf.data import fresh
from caf.data import hydraulic as h

N = 3                                                       # cycles in the fake zip
PROF = [(3, 100, 0, 130, 1), (20, 73, 2, 115, 0), (100, 90, 1, 90, 0)]


def value(k, c, t, r, rate):
    """Sample r of second t of cycle c of sensor k: block mean = 1000 k + 10 c + t + 0.5, whatever the rate."""
    return 1000 * k + 10 * c + t + (r + 0.5) / rate


def fake_zip(path):
    names = h.HYD["sensors"] + h.HYD["virtual"]
    rate = dict(h.HYD["rate"], CE=1, CP=1, SE=1)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("profile.txt", "".join("\t".join(map(str, p)) + "\n" for p in PROF))
        z.writestr("documentation.txt", "fake\n")
        for k, s in enumerate(names, 1):
            r = rate[s]
            rows = ["\t".join(f"{value(k, c, t, i, r):.4f}" for t in range(60) for i in range(r)) for c in range(N)]
            z.writestr(f"{s}.txt", "\n".join(rows) + "\n")
    return path


@pytest.fixture
def zp(tmp_path):
    return fake_zip(tmp_path / "hydraulic.zip")


def test_closed_without_freeze_2(monkeypatch, zp):
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-1")     # freeze-1 exists, freeze-2 does not
    with pytest.raises(fresh.Closed):
        h.allowed("PS1.txt")
    for s in h.HYD["sensors"] + h.HYD["virtual"]:
        with pytest.raises(fresh.Closed):
            h.allowed(f"{s}.txt")
    with pytest.raises(fresh.Closed):
        h.signals(zp)
    for n in ("profile.txt", "documentation.txt", "description.txt"):
        assert h.allowed(n) == n
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-2")
    assert h.allowed("PS1.txt") == "PS1.txt"


def test_profile_parsing(monkeypatch, zp):
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": False)
    p, names = h.profile(zp)
    assert names == ("cooler", "valve", "pump", "accumulator", "stable")
    assert p.shape == (N, 5) and p.dtype.kind == "i" and p.tolist() == [list(r) for r in PROF]


def test_signals_average_to_1hz_in_sensor_order(monkeypatch, zp):
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-2")
    x = h.signals(zp)
    assert x.shape == (N, 60, 14) and x.dtype == np.float64
    k, c, t = np.arange(1, 15), np.arange(N)[:, None, None], np.arange(60)[None, :, None]
    assert np.allclose(x, 1000 * k + 10 * c + t + 0.5, atol=1e-3)                  # 100, 10 and 1 Hz all give the block mean
    assert set(np.unique(np.round(x // 1000)).astype(int)) == set(range(1, 15))     # the virtual sensors (k = 15..17) are left out
    assert sorted(set(h.HYD["rate"].values())) == [1, 10, 100] and tuple(h.HYD["rate"]) == h.HYD["sensors"] == tuple(h.HYD["units"])


def test_signals_refuse_wrong_shapes(monkeypatch, tmp_path):
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": True)
    zp = fake_zip(tmp_path / "a.zip")
    with zipfile.ZipFile(zp) as z, zipfile.ZipFile(tmp_path / "b.zip", "w") as w:
        for i in z.infolist():
            b = z.read(i.filename)
            w.writestr(i.filename, b.split(b"\n", 1)[1] if i.filename == "FS2.txt" else b)   # one cycle fewer in FS2
    with pytest.raises(ValueError, match="FS2"):
        h.signals(tmp_path / "b.zip")


@pytest.mark.skipif(not h.ZIP.exists(), reason="data not here")
def test_real_profile_matches_documentation():
    p, _ = h.profile()
    count = lambda j: {int(v): int((p[:, j] == v).sum()) for v in np.unique(p[:, j])}  # noqa: E731
    assert p.shape == (2205, 5)
    assert count(0) == {3: 732, 20: 732, 100: 741} and count(1) == {73: 360, 80: 360, 90: 360, 100: 1125}
    assert count(2) == {0: 1221, 1: 492, 2: 492} and count(3) == {90: 808, 100: 399, 115: 399, 130: 599} and count(4) == {0: 1449, 1: 756}
