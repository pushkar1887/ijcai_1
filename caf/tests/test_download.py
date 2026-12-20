"""The downloaders must survive a connection that drops in the middle of a file."""
import hashlib
import http.client
import io

import pytest


class Reply(io.BytesIO):
    status = 206

    def __init__(self, body, drop, headers=None):
        super().__init__(body)
        self.drop, self.headers = drop, headers or {}

    def read(self, *a):
        if self.drop:
            raise http.client.IncompleteRead(b"half", 4)
        return super().read(*a)


def test_vtac_retries_and_still_checks_the_sum(monkeypatch, tmp_path):
    from caf.data import get_vtac as g
    calls = []
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    monkeypatch.setattr(g.urllib.request, "urlopen", lambda *a, **k: calls.append(1) or Reply(b"data", len(calls) < 3))
    assert g.one((tmp_path, "a/b.dat", hashlib.sha256(b"data").hexdigest())) == (4, None) and len(calls) == 3
    n, err = g.one((tmp_path, "a/c.dat", "0" * 64))
    assert n == 0 and "checksum" in err and not (tmp_path / "a" / "c.dat").exists()


def test_mmtep_retries(monkeypatch):
    pytest.importorskip("h5py")
    from caf.data import get_mmtep as g
    data, calls = bytes(range(200)), []

    def urlopen(req, timeout):
        a, z = map(int, req.headers["Range"][6:].split("-"))
        calls.append(1)
        return Reply(data[a:z + 1], len(calls) in (2, 3), {"Content-Range": f"bytes {a}-{z}/{len(data)}"})
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    monkeypatch.setattr(g.urllib.request, "urlopen", urlopen)
    w = g.Web(1, block=64)
    w.seek(50)
    b = bytearray(100)
    assert w.readinto(b) == 100 and bytes(b) == data[50:150]


def test_mmtep_damaged_spots(tmp_path, capsys):
    """Zero out one index block and one stretch of readings in a small file of the same layout: only the runs behind them are skipped."""
    h5py = pytest.importorskip("h5py")
    import numpy as np
    from caf.data import get_mmtep as g
    p, where = tmp_path / "t.h5", "/Mode2/SingleFault/SimulationCompleted/IDV17/Mode2_IDVInfo_17_100"
    with h5py.File(p, "w") as f:
        for i in range(1, 201):
            f[f"{where}/Run{i}/processdata"] = np.full((1210, g.COLS), float(i))
    with h5py.File(p) as f:
        X, stop, names = g.fault(f, 2, 17, 16)
        assert names.tolist() == [f"SimulationCompleted/Run{i}" for i in range(1, 17)] and (X[:, 0, 0] == np.arange(1, 17)).all()
        row = f[f"{where}/Run2/processdata"].id.get_offset() + 5 * g.COLS * 8
        heads = {h5py.h5o.get_info(f[f"{where}/Run{i}"].id).addr: i for i in range(1, 201)}
    b = bytearray(p.read_bytes())
    b[row:row + 3 * g.COLS * 8] = bytes(3 * g.COLS * 8)
    at, gone = -1, []
    while not any(i <= 16 for i in gone):                                   # the first index block that holds one of the first 16 runs
        at = b.index(b"SNOD", at + 1)
        n = int.from_bytes(b[at + 6:at + 8], "little")
        gone = [heads[a] for a in (int.from_bytes(b[at + 16 + 40 * j:at + 24 + 40 * j], "little") for j in range(n)) if a in heads]
    b[at:at + 8 + 40 * n] = bytes(8 + 40 * n)
    p.write_bytes(b)
    with h5py.File(p) as f:
        X, stop, names = g.fault(f, 2, 17, 16)
    want = [i for i in range(1, 201) if i not in gone and i != 2][:16]
    assert names.tolist() == [f"SimulationCompleted/Run{i}" for i in want] and (X[:, :, 0] == np.array(want)[:, None]).all()
    assert "index damaged" in capsys.readouterr().out
