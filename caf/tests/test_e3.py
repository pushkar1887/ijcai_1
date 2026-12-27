"""E3 and E3R runner pieces that need no data (the locked sets are read only by the one E3R run, after the tag e3r)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "exp"))


def test_e3_jobs_and_settings_for_every_set():
    import e3
    assert e3.jobs("vitaldb", "learned") == [] and e3.jobs("vtac", "learned") == []          # ICU benches keep no raw samples
    assert [j[3] for j in e3.jobs("luo", "linear")] == list(range(10)) and {j[2] for j in e3.jobs("luo", "linear")} == {0}
    assert len(e3.jobs("hydraulic", "learned")) == 6 and len(e3.jobs("vitaldb", "linear")) == 1
    assert len(e3.jobs("plant", "linear")) == 25 and len(e3.jobs("dsads", "learned")) == 8
    assert (e3.FIELD["luo"], e3.FIELD["hydraulic"], e3.FIELD["vitaldb"]) == ("wearables", "plant", "icu") and set(e3.SPLIT) == {"vtac", "vitaldb"}
    assert set(e3.LOCKED) == {"luo", "hydraulic", "vitaldb"} and e3.KEEP_R.name == "e3r" and e3.TAG == "e3r"
    assert isinstance(e3.untouched(), bool)
