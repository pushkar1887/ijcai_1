"""VitalDB arrhythmia test set (round-2 fresh data): rhythm onsets during surgery, four waveform channels of one patient.

Labels: VitalDB Arrhythmia Database 1.0.0 (Eun et al., PhysioNet 2026, open access), data/raw/vitaldb_arrhythmia/.
Waveforms: VitalDB open dataset (Lee et al., Sci Data 2022, CC BY 4.0), FHIR slices of api.vitaldb.net stored unparsed by
caf/data/get_vitaldb.py in data/raw/vitaldb/<case>/<event>_<track>.json.gz.

Closed until the freeze: without the git tag `freeze-2`, `allowed` refuses every event except the one example (VITALDB["healthy"]).

Event rule, written down by the project before any data were opened:
- a change of the patient = one of the eight rhythm labels in RHYTHMS (file strings; README names in the comments);
- onset = time_second of a beat with such a label whose previous annotated beat is more than 10 s earlier or carries another label.
  A beat is a row with a beat type (N, S, V, U, P); rows without one are signal-quality markers or 'Noise' place holders
  (README: Noise segments have no beat-level annotations). The first beat of a file has no previous beat and is no onset;
- keep onsets at least 300 s after the start of the recording and at least 600 s after the previous kept onset; at most two per case;
- crop = [onset - 290 s, onset + 10 s]; the alarm, time 300 s of the crop, is onset + 10 s;
- split by case: cases with a kept event, sorted by case_id, permuted by numpy.random.default_rng(0).permutation;
  first 60 % train, next 15 % val (both rounded down), the rest test.

Time: time_second counts from the start of the recording (README, which loads it with vitaldb.load_case at 500 Hz; the values lie on a
360 Hz grid). The API's anonymised clock starts each case at its Encounter.period.start (2100-01-01T00:00:00Z for 395 of the 401 cases,
00:00:01Z for six): the track listing says its 60-s chunks run "from" that time, and period.end - period.start equals caseend of
metadata.csv in all 401 cases. So a beat at time_second t is at Encounter.period.start + t on the clock. Checked on the one example
(19_1): the largest |ECG II| lies a median 4 ms after the annotated R-peak, 96 % within 12 ms; shifting by 1 s loses the match.
Run Python on these downloads with -I.
"""
from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from caf.data import fresh

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
LABELS, DIR = RAW / "vitaldb_arrhythmia", RAW / "vitaldb"
VITALDB = dict(fs=250, alarm=300.0, tracks=("ECG_II", "ECG_V5", "ART", "PLETH"), healthy="19_1")
SRC = 500                                                                   # Hz of the SNUADC tracks
UNITS = dict(ECG_II="mV", ECG_V5="mV", ART="mmHg", PLETH="")              # origin.unit in the slices; finger pulse has none
PAD = SRC       # 1 s of the slice on each side goes through resample_poly too, so that its zero-padded edges fall outside the crop
RHYTHMS = ("AFIB/AFL",                       # Atrial Fibrillation (README table; the files write AFIB/AFL)
           "VT",                             # Ventricular Tachyarrhythmia
           "SVTA",                           # Supraventricular Tachyarrhythmia
           "Patterned Ventricular Ectopy",
           "Patterned Atrial Ectopy",
           "SND",                            # Sinus Node Dysfunction
           "WAP/MAT",                        # Wandering Atrial Pacemaker / Multifocal Atrial Rhythm
           "AVB")                            # Atrioventricular Block
BEATS = ("N", "S", "V", "U", "P")
GAP, FIRST, SPACING, PER_CASE, BEFORE, AFTER = 10.0, 300.0, 600.0, 2, 290.0, 10.0
CLOCK0 = datetime(2100, 1, 1, tzinfo=timezone.utc)
COLUMNS = ("record", "event", "onset_s", "rhythm", "split", "tracks_present")


def allowed(event):
    if event != VITALDB["healthy"] and not fresh.frozen("freeze-2"):
        raise fresh.Closed(f"vitaldb: {event} stays closed until the tag freeze-2 exists")
    return event


# ------------------------------------------------------------------------------------------------ labels -> events
def read_beats(path):
    """(time_second, rhythm_label) of every beat of one annotation file, in time order."""
    rows = csv.DictReader(Path(path).read_text(encoding="utf-8-sig").splitlines())
    b = [(float(r["time_second"]), r["rhythm_label"].strip()) for r in rows if r["beat_type"].strip() in BEATS]
    return sorted(b, key=lambda v: v[0])


def onsets(beats):
    """Beats with a change label whose previous beat is more than GAP s earlier or carries another label."""
    return [(t, r) for (tp, rp), (t, r) in zip(beats[:-1], beats[1:]) if r in RHYTHMS and (t - tp > GAP or r != rp)]


def keep(ons):
    """At least FIRST s into the recording, at least SPACING s after the previous kept onset, at most PER_CASE."""
    out = []
    for t, r in ons:
        if len(out) < PER_CASE and t >= FIRST and (not out or t - out[-1][0] >= SPACING):
            out.append((t, r))
    return out


def kept_events(labels=None):
    """[(case_id, onset_s, rhythm)] over all annotation files."""
    d = Path(labels or LABELS) / "Annotation_Files"
    out = []
    for p in sorted(d.glob("Annotation_file_*.csv"), key=lambda p: int(p.stem.split("_")[-1])):
        out += [(p.stem.split("_")[-1], t, r) for t, r in keep(onsets(read_beats(p)))]
    return out


def split_cases(cases):
    c = np.array(sorted(set(cases), key=int))
    p, n = np.random.default_rng(0).permutation(c), len(c)
    a, b = int(np.floor(0.6 * n)), int(np.floor(0.15 * n))
    return {str(k): s for part, s in ((p[:a], "train"), (p[a:a + b], "val"), (p[a + b:], "test")) for k in part}


def tracks_present(bundle):
    """Short names, in VITALDB order, of the four tracks listed in a case's Observation?_summary=true bundle."""
    codes = {c["code"] for e in bundle.get("entry", []) for c in e["resource"]["code"]["coding"]}
    return [t for t in VITALDB["tracks"] if f"SNUADC/{t}" in codes]


def event_table(kept, tracks):
    """Rows of events.csv; tracks = {case: [short names]}."""
    split, k, out = split_cases(c for c, _, _ in kept), {}, []
    for c, t, r in kept:
        k[c] = k.get(c, 0) + 1
        out.append(dict(record=c, event=f"{c}_{k[c]}", onset_s=repr(float(t)), rhythm=r, split=split[c], tracks_present=";".join(tracks[c])))
    return out


def write_events(rows, path=None):
    p = Path(path or DIR / "events.csv")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_events(path=None):
    return list(csv.DictReader(Path(path or DIR / "events.csv").read_text(encoding="utf-8").splitlines()))


def vitaldb_index():
    """Label side only (allowed before the freeze): list of dict(record, event, split, true). Every event is a rhythm onset."""
    return [dict(record=r["record"], event=r["event"], split=r["split"], true=True) for r in read_events()]


# ------------------------------------------------------------------------------------------------ time on the anonymised clock
def when(s):
    """ISO time of the API (2100-01-01T00:01:00.000Z) -> aware datetime."""
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def iso(t):
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def case_start(encounter):
    return when(encounter["period"]["start"])


def crop_clock(case, onset, meta=None):
    """Clock times of the crop [onset - BEFORE, onset + AFTER] of one case."""
    p = Path(meta or DIR / "meta") / f"{case}_encounter.json"
    t0 = case_start(json.loads(p.read_text(encoding="utf-8")))
    return t0 + timedelta(seconds=onset - BEFORE), t0 + timedelta(seconds=onset + AFTER)


def slice_path(case, event, track):
    return DIR / str(case) / f"{event}_{track}.json.gz"


# ------------------------------------------------------------------------------------------------ slices -> arrays
def chunks(body):
    """[(start time, period in s, physical values, unit)] of one Observation search response: a Bundle of 60-s Observations whose
    effectivePeriod gives start and end and whose valueSampledData holds raw ADC integers separated by spaces (as seen in the example).
    physical = raw * factor + origin; E, L, U (FHIR: error, below and above detection limit) -> NaN. A chunk whose number of samples
    does not fill its period is refused: the example had no gaps, so another way of marking them must not be guessed."""
    d = json.loads(body)
    if any(lk.get("relation") == "next" for lk in d.get("link", [])) or d.get("total", len(d.get("entry", []))) != len(d.get("entry", [])):
        raise ValueError("the response has more pages; ask for more entries per page")
    out = []
    for e in d.get("entry", []):
        o = e["resource"]
        s, per = o["valueSampledData"], o.get("effectivePeriod", {})
        if int(s.get("dimensions", 1)) != 1:
            raise ValueError(f"{o.get('id')}: {s.get('dimensions')} dimensions")
        raw = np.array([np.nan if v in ("E", "L", "U") else float(v) for v in s.get("data", "").split()])
        t, dt = when(per.get("start") or o.get("effectiveDateTime") or o.get("effectiveInstant")), float(s["period"]) / 1000.0
        if "end" in per and round((when(per["end"]) - t).total_seconds() / dt) != len(raw):
            raise ValueError(f"{o.get('id')}: {len(raw)} samples for {per['start']} .. {per['end']}")
        out.append((t, dt, raw * float(s.get("factor", 1.0)) + float(s["origin"]["value"]), s["origin"].get("unit", "")))
    return out


def place(parts, start, n, fs=SRC):
    """Samples of the chunks on a grid of n samples at fs Hz from `start`; NaN where no chunk has a sample."""
    x = np.full(n, np.nan)
    for t, dt, v, _ in parts:
        if abs(dt * fs - 1) > 1e-9:
            raise ValueError(f"sample period {dt} s, expected {1 / fs} s")
        i = int(round((t - start) / timedelta(microseconds=1) * fs / 1e6))
        a, b = max(i, 0), min(i + len(v), n)
        if b > a:
            x[a:b] = v[a - i: b - i]
    return x


def down(x):
    """500 Hz -> 250 Hz with resample_poly(x, 1, 2). Gaps are bridged linearly for the filter only and are NaN again afterwards
    (an output sample is NaN where either of its two input samples is)."""
    from scipy.signal import resample_poly
    bad = np.isnan(x)
    if bad.any():
        k = np.flatnonzero(~bad)
        x = x.copy()
        x[bad] = np.interp(np.flatnonzero(bad), k, x[k])
    y = resample_poly(x, 1, 2)
    y[(bad[0::2] | bad[1::2])[: len(y)]] = np.nan
    return y


def vitaldb(record, event):
    """ECG II, ECG V5, arterial pressure, finger pulse (None where the track is missing or all NaN): physical units (mV, mV, mmHg,
    no unit), 250 Hz, the first 300 s of the crop, i.e. samples 0 to 75000, the alarm at the end; NaN where the slice has no sample.
    resample_poly(x, 1, 2) runs on the crop plus PAD samples of the slice on each side, which are then cut off."""
    allowed(event)
    r = next(v for v in read_events() if v["record"] == str(record) and v["event"] == event)
    start, _ = crop_clock(record, float(r["onset_s"]))
    n, m, out = int(round((BEFORE + AFTER) * SRC)), PAD, []
    for track in VITALDB["tracks"]:
        p, x = slice_path(record, event, track), None
        if p.exists():
            parts = chunks(gzip.decompress(p.read_bytes()))
            if {u for *_, u in parts} - {UNITS[track]}:
                raise ValueError(f"{event} {track}: units {sorted({u for *_, u in parts})}, expected {UNITS[track]!r}")
            x = place(parts, start - timedelta(seconds=m / SRC), n + 2 * m)
        if x is None or np.isnan(x[m: m + n]).all():
            out.append(None)
        else:
            out.append(down(x)[m // 2: m // 2 + int(VITALDB["alarm"] * VITALDB["fs"])])
    return out
