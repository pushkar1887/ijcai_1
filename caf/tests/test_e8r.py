"""E8R's labels on made-up data only (the locked sets are read only by the one E8R run, after the tag e8r)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


def test_luo_surfaces_follow_table_3():
    import e8
    s = [e8.surface(t) for t in range(1, 58)]
    assert s[:3] == [-1, -1, -1] and all(s.count(c) == 6 for c in range(9))           # 3 calibration trials, 6 per surface
    assert [e8.surface(t) for t in (4, 9, 10, 15, 16, 17, 26, 27, 28, 29, 38, 39, 40, 41, 50, 51, 52, 57)] == [0, 0, 1, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 8]
    assert e8.SURFACES[e8.surface(9)] == "flat even"                     # the paper's example: trial 9 is flat even


def test_valve_labels_window_t_is_cycle_t_plus_1():
    import e8
    cond = np.zeros((12, 4), int)
    cond[:, 1] = [100, 100, 90, 90, 80, 80, 73, 73, 100, 90, 80, 73]
    B = SimpleNamespace(first=np.array([0, 6]), live=np.array([6, 5]), cond=cond)
    lab = e8.valve_labels(B, np.array([0, 1]), 5)
    assert lab.tolist() == [[0, 1, 1, 2, 2], [3, 0, 1, 2, -1]]
    cond[3, 1] = 55
    try:
        e8.valve_labels(B, np.array([0]), 5)
        raise AssertionError("an unknown valve condition must stop")
    except ValueError:
        pass


def test_ventricular_and_guards():
    import e8
    assert set(e8.VENTRICULAR) == {"VT", "Patterned Ventricular Ectopy"} and e8.TAG == "e8r" and set(e8.LOCKED) == {"luo", "hydraulic", "vitaldb"}
    assert all(e8.ALPHA[d] == 0.10 for d in e8.LOCKED) and isinstance(e8.untouched(), bool)
