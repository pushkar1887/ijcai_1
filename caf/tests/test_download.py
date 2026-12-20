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
