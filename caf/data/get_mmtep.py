"""Download part of the multi-mode TEP data (Reinartz et al. 2021, DTU Data 13385936, CC0) by reading pieces of the six 22-GB files.

Per mode and process fault (1 to 28, full magnitude): the first RUNS runs, completed ones first, then runs in which the plant tripped;
hours 0 to 60 of 100 (the fault starts at hour 30), 41 sensors and 12 manipulated variables every 3 minutes. One .npz per mode and fault. Resumes.
The published files have damaged spots filled with zeros (mode 2, faults 17, 18 and 28). A run behind one is skipped and the next readable run in order is taken.
Run from the project folder:  python -I caf/data/get_mmtep.py <target folder> [--modes 1 2 3 4 5 6] [--faults 1 2 ...] [--runs 16]
"""
import argparse
import http.client
import io
import re
import sys
import time
import urllib.request
from pathlib import Path

import h5py
import numpy as np

FILES = {1: 26003087, 2: 26003162, 3: 26003492, 4: 26024015, 5: 26028068, 6: 26034659}
ROWS, COLS = 1201, 54                                                       # time + 41 measured + 12 manipulated


class Web(io.RawIOBase):
    """A remote file read in blocks. Every block asks the official link again, because the address behind it is valid for 10 seconds only."""

    def __init__(self, fid, block=1 << 18, keep=400):
        self.url, self.b, self.keep, self.pos, self.c, self.got = f"https://ndownloader.figshare.com/files/{fid}", block, keep, 0, {}, 0
        self.n = int(self._ask(0, 0)[1].split("/")[1])

    def _ask(self, a, z):
        for k in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{z}", "User-Agent": "python-urllib"}), timeout=120) as r:
                    b = r.read()
                    if r.status != 206 or len(b) != z - a + 1 or not r.headers["Content-Range"].startswith(f"bytes {a}-{z}/"):
                        raise OSError("not the requested piece")
                    return b, r.headers["Content-Range"]
            except (OSError, http.client.HTTPException):
                if k == 5:
                    raise
                time.sleep(3 * 2 ** k)

    readable = seekable = lambda self: True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = [0, self.pos, self.n][w] + o
        return self.pos

    def readinto(self, m):
        n, k = min(len(m), self.n - self.pos), 0
        while k < n:
            i, o = divmod(self.pos, self.b)
            if i not in self.c:
                if len(self.c) >= self.keep:
                    self.c.pop(next(iter(self.c)))
                self.c[i] = self._ask(i * self.b, min((i + 1) * self.b, self.n) - 1)[0]
                self.got += len(self.c[i])
            p = self.c[i][o:o + n - k]
            m[k:k + len(p)] = p
            k, self.pos = k + len(p), self.pos + len(p)
        return n


def number(s):
    return int(re.search(r"(\d+)$", s)[1])


def members(g):
    """Run names in order. If the group's index is damaged it cannot be listed, but most runs still open by name (Run1 to Run200)."""
    if g is None:
        return []
    try:
        return sorted(g, key=number)
    except RuntimeError as e:
        print(f"{g.name}: index damaged ({e}), opening runs by name", flush=True)
        return [f"Run{i}" for i in range(1, 201)]


def zeroed(x):
    """A row of zeros only, time included, cannot be a reading: the plant runs at about 2700 kPa."""
    return bool((x == 0).all(1).any())


def fault(f, mode, idv, runs):
    X, stop, names = [], [], []
    for kind in ("SimulationCompleted", "SimulationStopped"):
        g = f.get(f"/Mode{mode}/SingleFault/{kind}/IDV{idv}/Mode{mode}_IDVInfo_{idv}_100")
        for r in members(g):
            if len(X) == runs:
                break
            try:
                d = g[r]["processdata"]
            except (KeyError, RuntimeError) as e:
                print(f"{g.name}/{r}: skipped, {e}", flush=True)
                continue
            if d.shape[1] != COLS:
                raise ValueError(f"{d.name}: {d.shape}")
            x = np.full((ROWS, COLS), np.nan, np.float32)
            x[: min(ROWS, d.shape[0])] = d[:ROWS]
            if zeroed(x):
                print(f"{g.name}/{r}: skipped, rows of zeros", flush=True)
                continue
            X.append(x), stop.append(d.shape[0]), names.append(f"{kind}/{r}")
    return np.array(X), np.array(stop), np.array(names)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--modes", type=int, nargs="*", default=list(FILES))
    ap.add_argument("--faults", type=int, nargs="*", default=list(range(1, 29)))
    ap.add_argument("--runs", type=int, default=16)
    ar = ap.parse_args()
    out, bad, lost = Path(ar.target), 0, 0
    out.mkdir(parents=True, exist_ok=True)
    for m in ar.modes:
        todo = [k for k in ar.faults if not (out / f"mode{m}_idv{k:02d}.npz").exists()]
        if not todo:
            continue
        w = Web(FILES[m])
        with h5py.File(w, "r") as f:
            for k in todo:
                t, g0 = time.time(), w.got
                try:
                    X, stop, names = fault(f, m, k, ar.runs)
                except RuntimeError as e:                                       # HDF5 finds damaged structure; a lost connection raises OSError or HTTPException and still stops the run
                    print(f"mode {m} fault {k}: UNREADABLE, {e}", flush=True)
                    lost += 1
                    continue
                bad += len(X) < ar.runs
                tmp = out / f"mode{m}_idv{k:02d}.part"
                with open(tmp, "wb") as h:
                    np.savez_compressed(h, X=X, length=stop, run=names)
                tmp.replace(out / f"mode{m}_idv{k:02d}.npz")
                print(f"mode {m} fault {k}: {len(X)} runs, {sum('Stopped' in n for n in names)} tripped, {(w.got - g0) / 2**20:.0f} MB, {time.time() - t:.0f} s", flush=True)
    print("faults with fewer runs than asked:", bad, "| unreadable:", lost)
    sys.exit(lost > 0)
