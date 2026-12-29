"""E1R-3 (plan 10) on made-up data only: its two arms are exactly sweep r5's, R5J survives what VitalDB has (channels without data, a patient
with no channel at all, one window), and level 1 of plan 9.5 is read from unrounded numbers. No locked set is read."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
from caf import recipe  # noqa: E402
from caf.fields.icu import Icu  # noqa: E402
import dev2  # noqa: E402
import e1r3  # noqa: E402
import e1r3_test  # noqa: E402

DEV = {"wearables": "dsads", "plant": "plant", "icu": "vtac"}


def test_arms_are_sweep_r5s():
    """The combination is sweep r5's "R5J+R5C" in the ICU and "R5C copy branch" elsewhere; "V3 check" is VOUCH-3 (recipe.V3)."""
    for data, field in e1r3.FIELD.items():
        a, r5 = e1r3.arms(data), dev2.VARIANTS("r5", DEV[field])
        name = "R5J+R5C" if field == "icu" else "R5C copy branch"
        assert a["VOUCH"][:2] == r5[name] and a["VOUCH"][2] == dev2.JOINT_ROWS.get(name, "patient")
        assert a["V3 check"][:2] == recipe.V3[field] == r5["V3 check"] and a["V3 check"][2] == "patient"
        assert a["VOUCH"][0].branch == ("copy",) and "copy" in a["VOUCH"][0].kinds


def test_icu_joint_on_windows_with_missing_channels():
    """R5J on what only the locked ICU set has: a channel that never has data, a patient with no channel at all, a window without data,
    a column that no patient has. The fit stays finite (NaN counts as no evidence, as in VOUCH-3's one row per patient)."""
    g = np.random.default_rng(2)
    data = {w: dict(x=g.normal(size=(n, 1, 6))) for w, n in enumerate([3, 1, 4, 2, 5])}
    data[0]["x"][:, :, 3:5] = np.nan
    data[1]["x"][:] = np.nan
    data[2]["x"][1] = np.nan
    for w in data:
        data[w]["x"][:, :, 5] = np.nan
    mad = {w: np.where(np.arange(6) < 5, 1.0, np.nan) for w in data}
    for rows in ("window", "patient"):
        f = SimpleNamespace(data=data, mad=mad, flat=lambda b: b["x"], joint_rows=rows)
        model = Icu.fit(f, list(data))
        assert all(np.isfinite(m).all() for m in model), rows
        assert model[3].shape == (6, 6)
        z = np.nan_to_num((data[1]["x"] - model[1]) / model[2]) @ model[3]
        assert np.isfinite(z).all() and np.allclose(z, 0)          # a patient without data gives no joint evidence


def test_level1_uses_unrounded_numbers():
    """A loss that would print as -0.000 is still a loss; 0 exactly is a tie and passes."""
    L = e1r3_test.decide({"plant": 0.0, "wearables": -0.0004, "icu": 0.04})
    assert "no pass" in L[1] and L[0].endswith("-> pass") and L[-1].startswith("E1R-3, level 1: 2 of 3 fields -> PASS")
    assert e1r3_test.decide({"plant": -0.0004, "wearables": -0.01, "icu": 0.04})[-1].startswith("E1R-3, level 1: 1 of 3 fields -> NO PASS")
