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


@need("docs/vtac/benchmark_data_split.csv")
def test_vtac_index_matches_the_plan():
    d = f.vtac_index()
    true = {s: len({r["record"] for r in d if r["split"] == s and r["true"]}) for s in ("train", "val", "test")}
    assert len(d) == 5037 and sum(r["true"] for r in d) == 1441 and true == {"train": 627, "val": 79, "test": 71}
    part = {s: {r["record"] for r in d if r["split"] == s} for s in true}
    assert not (part["train"] & part["test"]) and not (part["val"] & part["test"])


@need("vtac/annotated_waveforms/003c13/003c13_0115.dat")
def test_vtac_channels():
    x = f.vtac("003c13", "003c13_0115")
    assert next(r["split"] for r in f.vtac_index() if r["event"] == "003c13_0115") == "train"
    assert [v is not None for v in x] == [True, True, False, True] and all(len(v) == 75000 for v in x if v is not None)


def test_mmtep_cuts_the_right_hours(monkeypatch, tmp_path):
    """Made-up file: the value is the hour, the second run stops at hour 37.1."""
    (tmp_path / "mmtep").mkdir()
    t = np.arange(1201) / 20
    X = np.repeat(np.floor(t)[None, :, None], 2, 0).repeat(54, 2).astype(np.float32)
    X[:, :20, 2] = 2700                                                     # hour 0 is not a row of zeros in a real file
    X[1, 743:] = np.nan
    np.savez(tmp_path / "mmtep" / "mode1_idv01.npz", X=X, length=np.array([2001, 743]))
    monkeypatch.setattr(f, "RAW", tmp_path)
    monkeypatch.setattr(f, "frozen", lambda: False)
    Z, live, N = f.mmtep(1, 1)
    assert Z.shape == (2, 480, 53) and live.tolist() == [24, 7] and N.shape == (2, 480, 53)
    assert Z[0, 0, 0] == 30 and Z[0, -1, 0] == 53 and N[0, 0, 0] == 5 and N[0, -1, 0] == 28
    with pytest.raises(f.Closed):
        f.mmtep(2, 1)
    X[1, 700] = 0
    np.savez(tmp_path / "mmtep" / "mode1_idv01.npz", X=X, length=np.array([2001, 743]))
    with pytest.raises(ValueError, match="rows of zeros"):
        f.mmtep(1, 1)
