"""Loader format checks on tiny synthetic files (no downloads needed)."""
import numpy as np

from caf.data import pamap2, sleepedf, tep


def test_pamap2_columns_and_labels(tmp_path):
    T = 1000
    rows = np.zeros((T, 54))
    rows[:, 0] = np.arange(T) / 100
    rows[:500, 1], rows[500:, 1] = 4, 0                     # walking, then transient
    rows[:, 2] = np.nan
    for name, s in pamap2.IMU_START.items():
        rows[:, s + 1:s + 4] = 1.0 + s                       # acc +-16 g
        rows[:, s + 4:s + 7] = -99.0                         # acc +-6 g (must be ignored)
        rows[:, s + 7:s + 10] = 2.0 + s                      # gyro
    rows[100:110, 4] = np.nan                                # a hand dropout
    path = tmp_path / "subject101.dat"
    np.savetxt(path, rows, fmt="%.4f")
    d = pamap2.load_subject(path)
    assert d["X"].shape == (T, 3, 6)
    assert np.allclose(d["X"][0, 1, :3], 1.0 + 20) and np.allclose(d["X"][0, 1, 3:], 2.0 + 20)
    assert not np.any(d["X"] == -99.0)
    assert (d["y"][:500] == pamap2.ACT_INDEX[4]).all() and (d["y"][500:] == -1).all()
    s = pamap2.summarize(d)
    assert s["nan_fraction_per_imu"]["hand"] == 0.01
    starts, labs = pamap2.window_labels(d["y"])
    assert labs[0] == pamap2.ACT_INDEX[4] and labs[-1] == -1


def test_sleep_trim_keeps_margin():
    y = np.array([0] * 100 + [2] * 50 + [0] * 100)
    keep = sleepedf.trim_mask(y, wake_margin_epochs=60)
    assert keep.sum() == 50 + 120 and keep[40] and not keep[39]


def test_tep_groups_partition_variables():
    idx = sorted(i for v in tep.GROUP_INDEX.values() for i in v)
    assert idx == list(range(52))
