"""Loaders of the fresh datasets: the lock, and units on the ONE healthy file that the plan allows. Skipped where the data are not present."""
import numpy as np
import pytest

from caf.data import fresh as f

need = lambda p: pytest.mark.skipif(not (f.RAW / p).exists(), reason="data not here")     # noqa: E731


@need("dsads/dsads.zip")
def test_fresh_files_are_locked_before_the_freeze(monkeypatch):
    monkeypatch.setattr(f, "frozen", lambda: False)
    for data in f.HEALTHY:
        assert f.allowed(data, f.HEALTHY[data]) == f.HEALTHY[data]
        with pytest.raises(f.Closed):
            f.allowed(data, "something else")
    with pytest.raises(f.Closed):
        f.dsads(1)


def gravity(x):
    return np.median(np.linalg.norm(np.median(x[: len(x) // 50 * 50, :, :3].reshape(-1, 50, x.shape[1], 3), 1), axis=-1), 0)


@need("dsads/dsads.zip")
def test_dsads_units():
    import zipfile
    with zipfile.ZipFile(f.RAW / "dsads" / "dsads.zip") as z:
        x = f.dsads_segment(z, 1, 1, 1)
    assert x.shape == (125, 5, 6) and np.all(np.abs(gravity(x) - 9.81) < 1.0) and np.abs(x[:, :, 3:]).max() < 1


@need("hugadb/hugadb_v1.zip")
def test_hugadb_units_and_labels():
    b = f.hugadb_labels()
    n = np.array([(v == 1).sum() for v in b.values()])
    assert f.HEALTHY["hugadb"] not in b or not b[f.HEALTHY["hugadb"]].any()
    assert [k for k, v in b.items() if (v < 0).any()] == ["Data/HuGaDB_v1_sitting_05_01.txt"]
    assert [int((n == k).sum()) for k in range(1, 7)] == [28, 43, 77, 5, 29, 283]          # as counted in plan 7.2
    x, y = f.hugadb(f.HEALTHY["hugadb"])
    assert x.shape[1:] == (6, 6) and np.all(np.abs(gravity(x) - 9.81) < 2.5) and set(y) <= set(range(1, 13))


@need("realdisp/realdisp.zip")
def test_realdisp_units():
    x, y = f.realdisp(f.HEALTHY["realdisp"], rows=3000)
    assert x.shape == (3000, 9, 6) and np.all(np.abs(gravity(x) - 9.81) < 1.5) and y.min() >= 0 and y.max() <= 33


@need("lbnl/sdahu.zip")
def test_lbnl_columns():
    x, on, t = f.lbnl(f.HEALTHY["lbnl"], rows=3000)
    assert x.shape == (3000, 19) and str(t[f.LBNL["first"]])[11:16] == "00:00" and 0 < on.mean() < 1 and (np.diff(t).astype("timedelta64[s]").astype(int) == 60).mean() > 0.99


@need("3w/dataset")
def test_3w_columns():
    pytest.importorskip("pyarrow")
    x, names, y, well = f.w3(f.HEALTHY["3w"])
    assert well == 1 and x.shape[1] == len(names) and set(np.unique(y[np.isfinite(y)])) <= {0.0} and "P-TPT" in names
