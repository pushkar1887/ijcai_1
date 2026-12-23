"""Luo 2020 loader on a made-up zip in the format of the one example file (names, 30 columns, ", " separated, blank fields), plus the
lock. The real download is touched only in the last test, and only through the one example member."""
import zipfile

import numpy as np
import pytest

from caf.data import fresh
from caf.data import luo

COLS = ("PacketCounter, SampleTimeFine, Acc_X, Acc_Y, Acc_Z, FreeAcc_X, FreeAcc_Y, FreeAcc_Z, Gyr_X, Gyr_Y, Gyr_Z, Mag_X, Mag_Y, Mag_Z, "
        "VelInc_X, VelInc_Y, VelInc_Z, OriInc_q0, OriInc_q1, OriInc_q2, OriInc_q3, Roll, Pitch, Yaw, Latitude, Longitude, Altitude, "
        "Vel_X, Vel_Y, Vel_Z")
ORDER = {"CC": 0, "95": 1, "93": 2, "8B": 3, "9B": 4, "B6": 5}                  # paper Table 4, in LUO['sensors'] order
f6 = lambda v: "" if v is None else f"{v:.6f}"                                  # noqa: E731


def row(counter, acc, gyr):
    """One line as in the example: counter, blank SampleTimeFine, Acc, decoy FreeAcc, Gyr, decoy Mag/VelInc/OriInc/Euler, blanks."""
    decoy = [777.0, 778.0, 779.0]
    v = [str(counter), ""] + [f6(a) for a in acc] + [f6(a) for a in decoy] + [f6(g) for g in gyr] + [f6(a) for a in decoy] * 2 \
        + [f6(a) for a in (1.0, 0.5, 0.5, 0.5, -179.0, -74.0, -77.0)] + ["", "", f6(0.0), "", "", ""]
    return ", ".join(v)


def member(p, t, sid):
    return f"input data_SD/{p}/{t}-000_00B432{sid}.txt.csv"


def write(path, files):
    """files: {member: [line, ...]}; folders and .mtb files added like in the real zip."""
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("input data_SD/", "")
        for p in sorted({n.split("/")[1] for n in files}):
            z.writestr(f"input data_SD/{p}/", "")
            z.writestr(f"input data_SD/{p}/1.mtb", b"\x00binary")
        for n, lines in files.items():
            z.writestr(n, "\r\n".join([COLS] + lines + [""]) + "\r\n")


def trial(p, t, start, n, drop=None, blank=(), repeat=()):
    """Six files of one trial. Sample i has raw counter (start + i) % 65536; Acc = (i, sensor index, 100 + trial), Gyr = (-i/1000, 0.5, t/10).
    drop: {sensor id: set of i missing}; blank: (sensor id, i) whose Acc_Y is blank; repeat: (sensor id, i) written twice, second copy wrong."""
    out = {}
    for sid in ("95", "B6", "CC", "9B", "8B", "93"):                         # not in sensor order on purpose
        k, lines = ORDER[sid], []
        for i in range(n):
            if i in (drop or {}).get(sid, ()):
                continue
            acc = [float(i), None if (sid, i) in blank else float(k), 100.0 + t]
            lines.append(row((start + i) % 65536, acc, [-i / 1000, 0.5, t / 10]))
            if (sid, i) in repeat:
                lines.append(row((start + i) % 65536, [-1.0, -1.0, -1.0], [9.0, 9.0, 9.0]))
        out[member(p, t, sid)] = lines
    return out


@pytest.fixture
def fake(tmp_path, monkeypatch):
    files = {}
    files.update(trial(1, 10, 5000, 17))                                     # written first: order must come from the trial number
    files.update(trial(1, 1, 65530, 40, drop={"95": {3, 8}, "93": set(range(7)), "B6": {39}}, blank={("8B", 10)}, repeat={("9B", 12)}))
    files.update(trial(1, 3, 200, 5))                                        # shorter than one window: left out
    files.update(trial(1, 2, 100, 20))
    files.update(trial(2, 1, 0, 9))
    path = tmp_path / "input_data_SD.zip"
    write(path, files)
    monkeypatch.setattr(luo, "ZIP", path)
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": True)
    return path


def test_names_map_to_person_trial_sensor():
    assert luo.parse(luo.LUO["healthy"]) == (1, 1, "trunk")
    assert [luo.parse(member(12, 34, s)) for s in ORDER] == [(12, 34, s) for s in luo.LUO["sensors"]]
    assert luo.parse("input data_SD/7/57-000_00B4329b.txt.csv") == (7, 57, "right_shank")
    assert luo.parse("input data_SD/1/22(1).mtb") is None and luo.parse("input data_SD/1/") is None and luo.parse("input data_SD/") is None
    with pytest.raises(ValueError, match="unknown sensor id"):
        luo.parse(member(1, 1, "AA"))
    assert luo.LUO["people"] == list(range(1, 31)) and luo.LUO["fs"] == 100


def test_trials_come_from_names_in_number_order(fake):
    assert luo.trials(1) == [1, 2, 3, 10] and luo.trials(2) == [1] and luo.trials(99) == []


def test_alignment_cutting_and_order(fake):
    L = 8
    X, info = luo.person(1, L=L)
    # trial 1: counters cross the wrap; right thigh starts after it, wrist misses 3 and 8, left shank misses the last sample
    common = sorted(set(range(40)) - {3, 8} - set(range(7)) - {39})
    keep1 = common[: len(common) // L * L]
    assert len(common) == 31 and len(keep1) == 24
    assert info == dict(trial_starts=[0, 24, 40], trials=[1, 2, 10])        # trial 3 (5 samples) left out; 20 -> 16, 17 -> 16
    assert X.shape == (56, 6, 6) and X.dtype == np.float64
    # every row holds one sample index across all six sensors (alignment), sensors in LUO order (mapping)
    expect_i = np.r_[keep1, np.arange(16), np.arange(16)]
    assert np.array_equal(X[:, :, 0], np.repeat(expect_i[:, None], 6, 1))
    good = ~np.isnan(X[:, :, 1])
    assert np.array_equal(X[:, :, 1][good], np.broadcast_to(np.arange(6.0), X.shape[:2])[good])
    # concatenation in trial order: Acc_Z = 100 + trial
    for a, b, t in zip(info["trial_starts"], info["trial_starts"][1:] + [len(X)], info["trials"]):
        assert np.all(X[a:b, :, 2] == 100 + t) and np.all(X[a:b, :, 5] == float(f"{t / 10:.6f}"))
    # a repeated counter keeps its first row
    assert np.all(X[:24, 4, 3:] != 9.0)


def test_blank_cell_is_nan(fake):
    X, info = luo.person(1, L=8)
    r = [i for i, v in enumerate(X[:24, 0, 0]) if v == 10][0]
    assert np.isnan(X[r, 3, 1]) and np.isnan(X).sum() == 1


def test_units_pass_through(tmp_path, monkeypatch):
    """The files hold m/s2 and rad/s (checked on the example's first rows), so values must come out unchanged: not times 9.81, not
    deg2rad, and not taken from FreeAcc, VelInc or OriInc."""
    acc, gyr = [9.707590, -0.045019, -2.753236], [0.010744, 0.078962, -0.021882]
    files = {member(3, 4, s): [row(24441 + i, acc, gyr) for i in range(4)] for s in ORDER}
    write(tmp_path / "u.zip", files)
    monkeypatch.setattr(luo, "ZIP", tmp_path / "u.zip")
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": True)
    X, info = luo.person(3, L=2)
    assert X.shape == (4, 6, 6) and info == dict(trial_starts=[0], trials=[4])
    assert np.array_equal(X, np.broadcast_to(np.array(acc + gyr), X.shape))


def test_lock_before_freeze_2(fake, monkeypatch):
    asked = []
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": asked.append(tag) or False)
    assert luo.allowed(luo.LUO["healthy"]) == luo.LUO["healthy"]
    for name in (member(1, 1, "95"), member(1, 2, "CC"), member(2, 1, "CC"), "anything"):
        with pytest.raises(fresh.Closed):
            luo.allowed(name)
    assert set(asked) == {"freeze-2"}
    with pytest.raises(fresh.Closed):
        luo.person(1, L=8)
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-2")
    assert luo.allowed(member(1, 1, "95")) == member(1, 1, "95")


def test_every_read_goes_through_allowed(fake, monkeypatch):
    seen, real = [], luo.allowed
    monkeypatch.setattr(luo, "allowed", lambda n: seen.append(n) or real(n))
    luo.person(1, L=8)
    assert sorted(seen) == sorted(member(1, t, s) for t in (1, 2, 3, 10) for s in ORDER)


@pytest.mark.skipif(not luo.ZIP.exists(), reason="data not here")
def test_the_example_member_parses():
    """Only the one example member; checks the first three rows printed when the format was learned."""
    with zipfile.ZipFile(luo.ZIP) as z:
        c, x = luo._read(z, luo.LUO["healthy"])
    assert c[:3].tolist() == [24441, 24442, 24443] and x.shape[1] == 6
    assert np.array_equal(x[:3], [[9.707590, -0.045019, -2.753236, 0.010744, 0.078962, -0.021882],
                                  [9.682645, -0.011918, -2.826165, 0.044119, 0.091839, -0.023922],
                                  [9.776739, -0.015038, -2.768629, 0.063516, 0.095238, -0.025653]])
