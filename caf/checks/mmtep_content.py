"""SHA-256 of the CONTENT (arrays X and length) of the multi-mode TEP extracts made by caf/data/get_mmtep.py, so a GitHub runner that downloads
them again from the source can show it holds the same numbers as this machine (file bytes differ by the zip time stamps). No data in the output.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\mmtep_content.py make data/raw/mmtep > caf/checks/mmtep_content_sha256.txt
                    python -I caf/checks/mmtep_content.py check data/raw/mmtep caf/checks/mmtep_content_sha256.txt [--modes 2 3]
"""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np


def digest(p):
    with np.load(p, allow_pickle=False) as z:
        h = hashlib.sha256()
        for k in ("X", "length"):
            a = np.ascontiguousarray(z[k])
            h.update(k.encode() + str(a.dtype).encode() + str(a.shape).encode() + a.tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("make", "check"))
    ap.add_argument("folder")
    ap.add_argument("list", nargs="?")
    ap.add_argument("--modes", type=int, nargs="*", default=[2, 3, 4, 5, 6])
    ar = ap.parse_args()
    names = sorted(f"mode{m}_idv{k:02d}.npz" for m in ar.modes for k in range(1, 29))
    if ar.what == "make":
        for n in names:
            print(n, digest(Path(ar.folder) / n))
        sys.exit(0)
    want = dict(line.split() for line in Path(ar.list).read_text().splitlines() if line.strip())
    bad = [n for n in names if digest(Path(ar.folder) / n) != want[n]]
    print(f"{len(names) - len(bad)} of {len(names)} files hold the same numbers" + (f"; different: {bad}" if bad else ""))
    sys.exit(1 if bad else 0)
