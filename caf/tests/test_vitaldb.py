"""VitalDB arrhythmia test set: event rule, split, time mapping, slice decoding, units, resampling, gaps and the lock.
Fake label files and fake FHIR responses (made-up numbers, in the format of the one example 19_1) in a tmp_path.
The last two tests read the real label files and the one example; they are skipped where the data are not present."""
import csv
import gzip
import json
from datetime import timedelta

import numpy as np
import pytest

from caf.data import fresh
from caf.data import vitaldb as V

HEAD = ("time_second", "beat_type", "rhythm_label", "bad_signal_quality", "bad_signal_quality_label")
FOUR = "ECG_II;ECG_V5;ART;PLETH"


# ------------------------------------------------------------------------------------------------ fakes
def label_file(d, case, rows):
    """rows: (time_second, beat_type, rhythm_label[, bad_signal_quality, bad_signal_quality_label])."""
    p = d / "Annotation_Files" / f"Annotation_file_{case}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEAD)
        for r in rows:
            w.writerow((repr(float(r[0])),) + tuple(r[1:3]) + (tuple(r[3:]) or ("False", "")))
    return p


def beats(times, label, kind="N"):
    return [(t, kind, label) for t in times]


def encounter(case, start="2100-01-01T00:00:00.000Z"):
    return {"resourceType": "Encounter", "id": str(case), "period": {"start": start, "end": "2100-01-01T05:00:00.000Z"}}


def tracks_bundle(case, names):
    e = [{"fullUrl": f"https://api.vitaldb.net/fhir/Observation/{case}-{k}-meta",
          "resource": {"resourceType": "Observation", "id": f"{case}-{k}-meta", "status": "final",
                       "code": {"coding": [{"system": "https://api.vitaldb.net/fhir/CodeSystem/track", "code": n, "display": n}], "text": n}},
          "search": {"mode": "match"}} for k, n in enumerate(names)]
    return {"resourceType": "Bundle", "type": "searchset", "total": len(e), "link": [{"relation": "self", "url": "x"}], "entry": e}


def slice_bundle(case, track, parts, factor=0.5, origin=10.0, unit="mV", n=30000):
    """parts: [(chunk start in s on the clock, tokens)], each a 60-s chunk at 500 Hz like the example."""
    e = []
    for k, (s, tok) in enumerate(parts):
        a, b = V.CLOCK0 + timedelta(seconds=s), V.CLOCK0 + timedelta(seconds=s + n / V.SRC)
        e.append({"fullUrl": f"https://api.vitaldb.net/fhir/Observation/{case}-76-c{k}",
                  "resource": {"resourceType": "Observation", "id": f"{case}-76-c{k}", "status": "final",
                               "category": [{"coding": [{"system": "http://terminology.hl7.org/CodeSystem/observation-category", "code": "vital-signs"}]}],
                               "subject": {"reference": "Patient/1"}, "encounter": {"reference": f"Encounter/{case}"},
                               "code": {"coding": [{"system": "https://api.vitaldb.net/fhir/CodeSystem/track", "code": f"SNUADC/{track}",
                                                    "display": f"SNUADC/{track}"}], "text": f"SNUADC/{track}"},
                               "effectivePeriod": {"start": V.iso(a), "end": V.iso(b)},
                               "valueSampledData": {"origin": {"value": origin, "unit": unit}, "period": 2.0, "factor": factor, "dimensions": 1,
                                                    "data": " ".join(tok)}},
                  "search": {"mode": "match"}})
    return {"resourceType": "Bundle", "type": "searchset", "total": len(e),
            "link": [{"relation": "self", "url": f"https://api.vitaldb.net/fhir/Observation?encounter={case}&_offset=0"}], "entry": e}


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "DIR", tmp_path / "vitaldb")
    monkeypatch.setattr(V, "LABELS", tmp_path / "labels")
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": False)
    return tmp_path


@pytest.fixture
def opened(home, monkeypatch):
    """Fake files only: act as if the tag freeze-2 existed."""
    monkeypatch.setattr(fresh, "frozen", lambda tag="freeze-1": tag == "freeze-2")
    return home


def put(obj, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(gzip.compress(json.dumps(obj).encode()) if p.suffix == ".gz" else json.dumps(obj).encode())


# ------------------------------------------------------------------------------------------------ event rule
def test_onsets_follow_the_rule(home):
    rows = (beats([1.0, 2.0], "AFIB/AFL")                         # first beat of the file: no previous beat, no onset
            + beats(np.arange(3.0, 400, 1.0), "N")
            + beats([400.0, 401.0], "AFIB/AFL")                   # label change: onset at 400
            + [(401.5, "", "N", "True", "Start1"), (402.0, "", "Noise"), (403.0, "Start", "N")]   # not beats
            + beats([402.5], "AFIB/AFL")                          # previous beat 401 AF, 1.5 s: no onset (the rows between are no beats)
            + beats([412.5], "AFIB/AFL")                          # exactly 10 s later: no onset
            + beats([423.0], "AFIB/AFL")                          # 10.5 s later: onset
            + beats([424.0, 425.0], "Noise", "U") + beats([426.0], "Unclassifiable", "V")   # labels that are no change
            + beats([427.0], "VT", "V") + beats([428.0], "SVTA", "S"))                    # each a new label: two onsets
    b = V.read_beats(label_file(home / "labels", 7, rows))
    assert all(t not in (401.5, 402.0, 403.0) for t, _ in b)
    assert V.onsets(b) == [(400.0, "AFIB/AFL"), (423.0, "AFIB/AFL"), (427.0, "VT"), (428.0, "SVTA")]
    assert set(V.RHYTHMS) == {"AFIB/AFL", "VT", "SVTA", "Patterned Ventricular Ectopy", "Patterned Atrial Ectopy", "SND", "WAP/MAT", "AVB"}


def test_keep_300_s_600_s_and_two_per_case():
    ons = [(299.9, "VT"), (300.0, "SND"), (899.9, "VT"), (900.0, "AVB"), (2000.0, "VT")]
    assert V.keep(ons) == [(300.0, "SND"), (900.0, "AVB")]
    assert V.keep([(500.0, "VT"), (700.0, "SND"), (1100.0, "AVB")]) == [(500.0, "VT"), (1100.0, "AVB")]   # 600 s after the last KEPT one
    assert V.keep([]) == []


def test_split_proportions_and_determinism():
    cases = [str(c) for c in range(1, 101)][::-1]
    s = V.split_cases(cases)
    assert s == V.split_cases(sorted(cases)) and [list(s.values()).count(k) for k in ("train", "val", "test")] == [60, 15, 25]
    perm = np.random.default_rng(0).permutation(np.array(sorted(cases, key=int)))
    assert [s[c] for c in perm] == ["train"] * 60 + ["val"] * 15 + ["test"] * 25
    s7 = V.split_cases(["10", "9", "2", "33", "4", "5", "6"])      # sorted as numbers; 4.2 and 1.05 are rounded down
    assert [list(s7.values()).count(k) for k in ("train", "val", "test")] == [4, 1, 2]
    p7 = np.random.default_rng(0).permutation(np.array(["2", "4", "5", "6", "9", "10", "33"]))
    assert [s7[c] for c in p7] == ["train"] * 4 + ["val"] + ["test"] * 2


def test_events_csv(home):
    d = home / "labels"
    label_file(d, 5, beats(np.arange(0.0, 500, 1.0), "N") + beats([500.0], "SND") + beats(np.arange(501.0, 1200), "N")
               + beats([1200.0], "AVB") + beats(np.arange(1201.0, 1900), "N") + beats([1900.0], "VT"))
    label_file(d, 12, beats(np.arange(0.0, 100, 1.0), "N") + beats([100.0], "VT"))             # too early: no event
    label_file(d, 30, beats(np.arange(0.0, 350, 1.0), "N") + beats([350.0], "Patterned Atrial Ectopy"))
    k = V.kept_events()
    assert k == [("5", 500.0, "SND"), ("5", 1200.0, "AVB"), ("30", 350.0, "Patterned Atrial Ectopy")]
    rows = V.event_table(k, {"5": ["ECG_II", "ART"], "30": list(V.VITALDB["tracks"])})
    V.write_events(rows)
    back = V.read_events()
    assert list(back[0]) == list(V.COLUMNS) and [r["event"] for r in back] == ["5_1", "5_2", "30_1"]
    assert back[0]["tracks_present"] == "ECG_II;ART" and back[2]["tracks_present"] == FOUR and float(back[1]["onset_s"]) == 1200.0
    assert back[0]["split"] == back[1]["split"] and V.vitaldb_index()[2] == dict(record="30", event="30_1", split=back[2]["split"], true=True)
    assert V.tracks_present(tracks_bundle(5, ["BIS/BIS", "SNUADC/ECG_II", "SNUADC/ART", "Solar8000/HR"])) == ["ECG_II", "ART"]


# ------------------------------------------------------------------------------------------------ time mapping and slices
def test_time_mapping(home):
    from caf.data import get_vitaldb as G
    put(encounter(8, "2100-01-01T00:00:01.000Z"), V.DIR / "meta" / "8_encounter.json")
    a, b = V.crop_clock("8", 400.5)
    assert V.iso(a) == "2100-01-01T00:01:51.500Z" and V.iso(b) == "2100-01-01T00:06:51.500Z" and (b - a).total_seconds() == 300
    assert G.slice_url("8", "ECG_II", a, b) == ("https://api.vitaldb.net/fhir/Observation?encounter=8&code=SNUADC/ECG_II"
                                                "&date=ge2100-01-01T00:01:51.500Z&date=le2100-01-01T00:06:51.500Z&_count=200")
    assert V.when("2100-01-01T06:37:00.000Z") - V.CLOCK0 == timedelta(hours=6, minutes=37)


def event_on_disk(case="8", onset=400.5, start="2100-01-01T00:00:01.000Z"):
    put(encounter(case, start), V.DIR / "meta" / f"{case}_encounter.json")
    V.write_events([dict(record=case, event=f"{case}_1", onset_s=repr(onset), rhythm="VT", split="test", tracks_present=FOUR)])
    c0 = (V.when(start) - V.CLOCK0).total_seconds() + onset - V.BEFORE    # crop start on the clock, s
    first = int(c0 // 60) * 60                                              # chunks on whole minutes, like the example
    return c0, [first + 60.0 * k for k in range(6)]


def test_loader_units_resampling_and_gaps(opened):
    c0, starts = event_on_disk()
    ramp = lambda s: [str(int(round(s * V.SRC)) + i) for i in range(30000)]                 # noqa: E731  raw = sample number on the clock
    ecg = [(s, ramp(s)) for s in starts if s != starts[3]]                                  # the 4th minute is missing
    tok = ramp(starts[1])
    for i in (100, 101, 7001):
        tok[i] = "E"
    ecg[1] = (starts[1], tok)
    put(slice_bundle(8, "ECG_II", ecg, factor=1.0, origin=0.0), V.slice_path("8", "8_1", "ECG_II"))
    put(slice_bundle(8, "ECG_V5", [(s, ["E"] * 30000) for s in starts]), V.slice_path("8", "8_1", "ECG_V5"))
    put(slice_bundle(8, "ART", [(s, ["-32213"] * 30000) for s in starts], factor=0.98745703125, origin=31861.366, unit="mmHg"),
        V.slice_path("8", "8_1", "ART"))                                                    # no PLETH file
    x = V.vitaldb("8", "8_1")
    assert x[1] is None and x[3] is None and len(x[0]) == len(x[2]) == 75000 == V.VITALDB["alarm"] * V.VITALDB["fs"]
    assert np.allclose(x[2], -32213 * 0.98745703125 + 31861.366)                           # physical = raw * factor + origin, mmHg
    i0, k = int(round(c0 * V.SRC)), np.arange(75000)
    want = i0 + 2.0 * k                                                                     # 250 Hz sample k = 500 Hz sample 2k of the crop
    gap = (k >= (starts[3] - c0) * 250) & (k < (starts[4] - c0) * 250)
    e = np.zeros(75000, bool)
    e[[(int(round(starts[1] * V.SRC)) + i - i0) // 2 for i in (100, 101, 7001)]] = True
    assert np.array_equal(np.isnan(x[0]), gap | e)
    ok = ~np.isnan(x[0])                                                                    # no filter edge inside the crop, the very ends included
    assert np.allclose(x[0][ok], want[ok], atol=1e-3) and ok[0] and ok[-1]


def test_loader_refuses_what_it_cannot_place(opened):
    c0, starts = event_on_disk()
    put(slice_bundle(8, "ECG_II", [(starts[0], ["1"] * 29000)]), V.slice_path("8", "8_1", "ECG_II"))
    with pytest.raises(ValueError, match="samples for"):                                    # a short chunk: gaps not marked
        V.vitaldb("8", "8_1")
    b = slice_bundle(8, "ECG_II", [(s, ["1"] * 30000) for s in starts])
    b["link"].append({"relation": "next", "url": "x"})
    put(b, V.slice_path("8", "8_1", "ECG_II"))
    with pytest.raises(ValueError, match="more pages"):
        V.vitaldb("8", "8_1")
    put(slice_bundle(8, "ECG_II", [(s, ["1"] * 30000) for s in starts], unit="uV"), V.slice_path("8", "8_1", "ECG_II"))
    with pytest.raises(ValueError, match="units"):
        V.vitaldb("8", "8_1")


def test_down_keeps_length_and_marks_gaps():
    x = np.sin(np.arange(150000) / 50.0)
    x[1001], x[5000:5010] = np.nan, np.nan
    y = V.down(x)
    assert len(y) == 75000 and np.flatnonzero(np.isnan(y)).tolist() == [500] + list(range(2500, 2505))
    assert np.allclose(y[100:400], np.sin(np.arange(200, 800, 2) / 50.0), atol=1e-3)


# ------------------------------------------------------------------------------------------------ the lock
def test_allowed_refuses_without_the_tag(home, monkeypatch):
    assert V.allowed(V.VITALDB["healthy"]) == V.VITALDB["healthy"]
    with pytest.raises(fresh.Closed):
        V.allowed("8_1")
    event_on_disk()
    with pytest.raises(fresh.Closed):
        V.vitaldb("8", "8_1")
    assert len(V.vitaldb_index()) == 1                                                       # labels stay open
    monkeypatch.setattr("caf.data.fresh.frozen", lambda tag="freeze-1": tag == "freeze-2")  # freeze-1 does not open it, freeze-2 does
    assert V.allowed("8_1") == "8_1"


# ------------------------------------------------------------------------------------------------ real labels and the one example
need = lambda p: pytest.mark.skipif(not (V.RAW / p).exists(), reason="data not here")      # noqa: E731


@need("vitaldb/events.csv")
def test_real_events_csv():
    d = V.read_events()
    split = {r["record"]: r["split"] for r in d}
    assert len(d) == 490 and len(split) == 401 and [list(split.values()).count(s) for s in ("train", "val", "test")] == [240, 60, 101]
    assert d == V.event_table(V.kept_events(), {r["record"]: r["tracks_present"].split(";") for r in d})
    four = [r for r in d if r["tracks_present"] == FOUR]
    assert min(four, key=lambda r: int(r["record"]))["event"] == V.VITALDB["healthy"]


@need("vitaldb/19/19_1_ECG_II.json.gz")
def test_example_units_and_r_peaks():
    x = V.vitaldb("19", "19_1")
    assert all(v is not None and len(v) == 75000 for v in x)
    c0 = float(next(r for r in V.read_events() if r["event"] == "19_1")["onset_s"]) - V.BEFORE
    b = np.array([t for t, _ in V.read_beats(V.LABELS / "Annotation_Files" / "Annotation_file_19.csv") if c0 + 0.5 < t < c0 + 299.5])
    z, i = x[0] - np.median(x[0]), np.round((b - c0) * 250).astype(int)
    off = np.array([np.argmax(np.abs(z[k - 25: k + 26])) - 25 for k in i]) / 250
    assert len(b) > 300 and abs(np.median(off)) < 0.012 and np.mean(np.abs(off) <= 0.012) > 0.9
    assert 20 < np.median(x[2]) < 200                                                         # arterial pressure in mmHg
