"""Download the VitalDB arrhythmia test set (round-2 fresh data). Resumes; nothing here decodes a waveform.

Labels: VitalDB Arrhythmia Database 1.0.0 (Eun et al., PhysioNet 2026, open access), every file checked by SHA-256.
Waveforms: VitalDB open dataset (Lee et al., Sci Data 2022, CC BY 4.0) through the public FHIR API of api.vitaldb.net.
Each slice response is stored as it came, gzip-compressed and unparsed; caf/data/vitaldb.py reads them (closed until the tag freeze-2).

Run from the project folder, in this order:
  python -I caf/data/get_vitaldb.py labels                  PhysioNet label files -> data/raw/vitaldb_arrhythmia/
  python -I caf/data/get_vitaldb.py events                  case start and track list per case (FHIR), then data/raw/vitaldb/events.csv
  python -I caf/data/get_vitaldb.py waves [--only EVENT]    slices of the four tracks per event -> data/raw/vitaldb/<case>/<event>_<track>.json.gz
At most 2 requests at a time, retries with back-off, stops if the server keeps refusing or answers with anything but JSON.
Slices travel gzip-encoded; the encoding is undone and the body compressed again as it is, never decoded. Each request goes to
data/raw/vitaldb/download_log.csv (time taken, result, URL; no sizes). The waves stage stops after the first 20 events if they point
to more than 2.5 GB in all.
"""
import argparse
import gzip
import hashlib
import http.client
import json
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from caf.data import vitaldb as V                                           # noqa: E402

PHYSIONET = "https://physionet.org/files/vitaldb-arrhythmia/1.0.0/"
API = "https://api.vitaldb.net"
UA = {"User-Agent": "python-urllib", "Accept": "application/json", "Accept-Encoding": "gzip"}
SAVE_AS = {"README.md": "README.txt"}                                       # the project keeps no .md files of others
TRIES, WORKERS, BUDGET, STREAK = 5, 2, 2.5e9, 5


class Refused(RuntimeError):
    """The server will not serve us (401/403, a bot check or an error page instead of JSON): stop at once."""


class Failed(RuntimeError):
    """One URL failed every try (network errors, 408, 429, 5xx): the waves stage logs it and goes on, and stops after STREAK in a row."""


def _after(e):
    try:
        return float(e.headers.get("Retry-After") or 0)
    except ValueError:
        return 0.0


def get(url, json_only=False):
    """Body of one GET (gzip transfer undone). Retries with back-off on network errors, 408, 429 and 5xx; Refused on 401/403,
    on a non-JSON answer (a bot check or an error page); Failed when every try failed. Other 4xx raise HTTPError."""
    err = None
    for k in range(TRIES):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180) as r:
                b, ct, ce = r.read(), r.headers.get("Content-Type", ""), r.headers.get("Content-Encoding", "")
            if ce == "gzip":
                b = gzip.decompress(b)
            elif ce not in ("", "identity"):
                raise Refused(f"{url}: content encoding {ce}")
            if json_only and ("json" not in ct or not b.lstrip()[:1] == b"{"):
                raise Refused(f"{url}: not a JSON answer ({ct})")
            return b
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise Refused(f"{url}: HTTP {e.code}")
            if e.code not in (408, 429) and e.code < 500:
                raise
            err, wait = e, _after(e)
        except (OSError, EOFError, http.client.HTTPException) as e:
            err, wait = e, 0.0
        time.sleep(max(wait, 5 * 2 ** k))
    raise Failed(f"{url}: {TRIES} tries failed, last error {err}")


def write(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    q.write_bytes(b)
    q.replace(p)


# ------------------------------------------------------------------------------------------------ labels (PhysioNet)
def labels():
    root = V.LABELS
    s = get(PHYSIONET + "SHA256SUMS.txt")
    write(root / "SHA256SUMS.txt", s)
    todo = [(n, h) for h, n in (v.split(maxsplit=1) for v in s.decode().splitlines() if v.strip())]

    def one(a):
        n, h = a
        p = root / SAVE_AS.get(n, n)
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == h:
            return 0
        b = get(PHYSIONET + n)
        if hashlib.sha256(b).hexdigest() != h:
            raise OSError(f"{n}: checksum differs")
        write(p, b)
        return len(b)

    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        size = sum(ex.map(one, todo))
    print(f"{len(todo)} label files present and checked, {size / 2**20:.1f} MB new, {time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ events (labels + FHIR case facts)
def case_facts(case):
    """Encounter (recording period on the anonymised clock) and the case's track list; label-side facts, stored as JSON."""
    out = {}
    for kind, url in (("encounter", f"{API}/fhir/Encounter/{case}"),
                      ("tracks", f"{API}/fhir/Observation?encounter={case}&_summary=true&category=vital-signs&_count=200")):
        p = V.DIR / "meta" / f"{case}_{kind}.json"
        if not p.exists():
            write(p, get(url, json_only=True))
        out[kind] = json.loads(p.read_text(encoding="utf-8"))
    return out


def events():
    kept = V.kept_events(V.LABELS)
    cases = sorted({r for r, _, _ in kept}, key=int)
    with ThreadPoolExecutor(WORKERS) as ex:
        facts = dict(zip(cases, ex.map(case_facts, cases)))
    rows = V.event_table(kept, {c: V.tracks_present(f["tracks"]) for c, f in facts.items()})
    V.write_events(rows, V.DIR / "events.csv")
    starts = {c: V.case_start(f["encounter"]) for c, f in facts.items()}
    print(f"{len(rows)} events from {len(cases)} cases -> {V.DIR / 'events.csv'}; case starts on the clock: "
          f"{sorted(set(starts.values()))[:5]}{' ...' if len(set(starts.values())) > 5 else ''}")


# ------------------------------------------------------------------------------------------------ waves (FHIR slices, stored unparsed)
def slice_url(case, track, a, b):
    q = [("encounter", str(case)), ("code", f"SNUADC/{track}"), ("date", "ge" + V.iso(a)), ("date", "le" + V.iso(b)), ("_count", "200")]
    return f"{API}/fhir/Observation?" + urllib.parse.urlencode(q, safe="/:")


def waves(only=None, budget=BUDGET):
    """Every (event, track) slice not yet on disk, in events.csv order, at most WORKERS requests at a time. Stops when the server
    refuses, after STREAK failed requests in a row, or when the first 20 events point to more than `budget` bytes in all."""
    rows = V.read_events(V.DIR / "events.csv")
    if only:
        rows = [r for r in rows if r["event"] in only]
    pairs = [(r, t) for r in rows for t in V.VITALDB["tracks"] if t in r["tracks_present"].split(";")]
    first20 = sum(1 for r, _ in pairs if r["event"] in {v["event"] for v in rows[:20]})
    log_path, lock = V.DIR / "download_log.csv", threading.Lock()
    if not log_path.exists():
        write(log_path, b"event,track,seconds,result,url\n")

    def log(r, track, t, result, url):                                       # no per-slice sizes: totals only
        with lock, open(log_path, "a", encoding="utf-8") as f:
            f.write(f"{r['event']},{track},{time.time() - t:.1f},{result},{url}\n")

    def one(r, track):
        """(bytes on disk, error or None) for one slice; Refused goes up."""
        p = V.slice_path(r["record"], r["event"], track)
        if p.exists():
            return p.stat().st_size, None
        a, b = V.crop_clock(r["record"], float(r["onset_s"]))
        url, t = slice_url(r["record"], track, a, b), time.time()
        try:
            z = gzip.compress(get(url, json_only=True), 6)
        except urllib.error.HTTPError as e:
            log(r, track, t, f"HTTP {e.code}", url)
            return 0, f"{r['event']} {track}: HTTP {e.code}"
        except Failed as e:
            log(r, track, t, "failed: " + str(e).split(": ", 1)[-1].replace(",", ";"), url)
            return 0, f"{r['event']} {track}: {str(e).split(': ', 1)[-1]}"
        write(p, z)
        log(r, track, t, "ok", url)
        return len(z), None

    t0, size, failed, streak, stop, j = time.time(), 0, [], 0, None, 0
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(one, r, t) for r, t in pairs]
        for j, f in enumerate(futs, 1):
            try:
                n, e = f.result()
            except Refused as x:
                stop = f"stopped, the server refused: {x}"
                break
            size += n
            failed += [e] if e else []
            streak = streak + 1 if e else 0
            if streak >= STREAK:
                stop = f"stopped: {STREAK} failed requests in a row"
                break
            if j == first20 and len(rows) > 20:
                est = size / first20 * len(pairs)
                print(f"first 20 events: {size / 2**20:.1f} MB, {est / 1e9:.2f} GB expected for {len(rows)} events "
                      f"(budget {budget / 1e9:.1f} GB), {time.time() - t0:.0f} s", flush=True)
                if est > budget:
                    stop = "stopped: over the budget"
                    break
            if j % 100 == 0:
                print(f"{j} of {len(pairs)} slices, {size / 2**20:.0f} MB, {time.time() - t0:.0f} s, {len(failed)} failed", flush=True)
        if stop:
            for f in futs:
                f.cancel()
    done = sum(V.slice_path(r["record"], r["event"], t).exists() for r, t in pairs)
    print(stop or "finished", f"| {done} of {len(pairs)} slices of {len(rows)} events on disk, {size / 2**20:.1f} MB counted, "
          f"{time.time() - t0:.0f} s, {len(failed)} failed", *failed[:20], sep="\n", flush=True)
    return stop is None and not failed and done == len(pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("labels", "events", "waves"))
    ap.add_argument("--only", nargs="*", help="waves: these event ids only")
    ar = ap.parse_args()
    try:
        ok = {"labels": lambda: labels() or True, "events": lambda: events() or True, "waves": lambda: waves(ar.only)}[ar.stage]()
    except (Refused, Failed) as e:
        print("stopped:", e)
        ok = False
    sys.exit(0 if ok else 1)
