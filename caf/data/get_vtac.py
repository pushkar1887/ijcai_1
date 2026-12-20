"""Download the annotated part of VTaC 1.1 (PhysioNet, CC BY-SA 4.0): 5,037 alarms, about 4.5 GB. Resumes; every file is checked by SHA-256.

Run from the project folder:  python -I caf/data/get_vtac.py <target folder> [--connections 4]
The target gets SHA256SUMS.txt, the label files and annotated_waveforms/. Only names listed in SHA256SUMS.txt are written.
"""
import argparse
import hashlib
import http.client
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/vtac/1.1/"
NAME = re.compile(r"(annotated_waveforms/[0-9a-f]+/[0-9a-f]+_\d+\.(dat|hea)|benchmark_data_split\.csv|event_labels\.csv|LICENSE\.txt)")


def get(name):
    with urllib.request.urlopen(urllib.request.Request(BASE + name, headers={"User-Agent": "python-urllib"}), timeout=120) as r:
        return r.read()


def one(a):
    root, name, sha = a
    p = root / name
    if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
        return 0, None
    err = None
    for k in range(5):
        try:
            b = get(name)
            if hashlib.sha256(b).hexdigest() != sha:
                raise OSError("checksum differs")
            p.parent.mkdir(parents=True, exist_ok=True)
            q = p.with_suffix(p.suffix + ".part")
            q.write_bytes(b)
            q.replace(p)
            return len(b), None
        except (OSError, http.client.HTTPException) as e:
            err = e
            time.sleep(5 * 2 ** k)
    return 0, f"{name}: {err}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--connections", type=int, default=4)
    ar = ap.parse_args()
    root = Path(ar.target)
    root.mkdir(parents=True, exist_ok=True)
    s = get("SHA256SUMS.txt")
    (root / "SHA256SUMS.txt").write_bytes(s)
    todo = [(root, n, h) for h, n in (v.split(maxsplit=1) for v in s.decode().splitlines() if v.strip()) if NAME.fullmatch(n)]
    print(len(todo), "files", flush=True)
    t0, size, bad = time.time(), 0, []
    with ThreadPoolExecutor(ar.connections) as ex:
        for i, (n, e) in enumerate(ex.map(one, todo), 1):
            size += n
            if e:
                bad.append(e)
            if i % 1000 == 0 or i == len(todo):
                print(f"{i} of {len(todo)}, {size / 2**20:.0f} MB new, {time.time() - t0:.0f} s, {len(bad)} failed", flush=True)
    print("\n".join(bad[:20]) or "all files present and checked")
    sys.exit(bool(bad))
