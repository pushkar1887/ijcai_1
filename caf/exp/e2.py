"""E2 (plan 10): faults we did not make. FRESH data, after the freeze. VOUCH (caf/recipe.py) against the baselines on real or author-made faults.
For every test run (a recording, or a day) the largest score per sensor, and every method's cuts; caf/exp/e2_test.py turns them into the table.

    hugadb    real broken gyroscopes (182 mixed recordings of 11 people), VOUCH and B1 to B7
    lbnl      four supply-air temperature biases against twelve equipment faults, three folds by kind, VOUCH and B1 to B7
    realdisp  self-placed and mutually displaced units against the ideal recordings of the same person, VOUCH and B1 to B4 (no pass line)

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e2.py <hugadb|lbnl|realdisp> <vouch|classic|learned> [--procs 3]   -> data/proc/e2/
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench, recipe  # noqa: E402

KEEP = ROOT / "data" / "proc" / "e2"
OPT = {"hugadb": recipe.HUGADB, "lbnl": recipe.PLANT, "realdisp": recipe.WEARABLES}
SA_TEMP = 1                                                                 # index of the supply-air temperature in fresh.LBNL["sensors"]
ZERO = {"subject6_self.log", "subject13_self.log", "subject15_mutual4.log"}  # REALDISP files that are zero everywhere (plan 7.4)
_B = {}


class Realdisp:
    """Ideal recordings as worlds (as in E1); the self-placed and mutual recordings of the test person as test runs."""
    folds = range(17)

    def __init__(self):
        import zipfile
        from caf.data import fresh
        from caf.fields import imu
        X = {p: fresh.realdisp(f"subject{p}_ideal.log")[0] for p in range(1, 18)}
        self.other = {}
        for n in sorted(zipfile.ZipFile(fresh.RAW / "realdisp" / "realdisp.zip").namelist()):
            if n.endswith(".log") and "ideal" not in n and n not in ZERO:
                p = int(n.split("_")[0][7:])
                X[n] = fresh.realdisp(n)[0]
                self.other.setdefault(p, []).append(n)
        self.I = imu.Imu(X, fresh.REALDISP["fs"], (16 * imu.G0, np.deg2rad(1200)))

    def worlds(self, k):
        return [p for p in range(1, 18) if p != k + 1], [k + 1]

    def field(self, train):
        self.I.reference(train)
        return self.I.field(train)

    def tests(self, k):
        p = k + 1
        out = []
        for key in [p] + self.other.get(p, []):
            b = self.I.batch(key)
            kind = "ideal" if key == p else key.split("_")[1].split(".")[0].rstrip("0123456789")
            out.append((b, kind, str(key)))
        return out


def get(data, raw):
    if (data, raw) not in _B:
        _B.clear()
        from caf import bench_fresh as bf
        _B[data, raw] = bf.HugadbBench(raw=raw) if data == "hugadb" else bf.LbnlBench() if data == "lbnl" else Realdisp()
    return _B[data, raw]


def test_runs(data, B, k):
    """[(batch, kind per run, label per run (N, M): 1 broken, 0 healthy, -1 unknown, name per run)]."""
    if data == "hugadb":
        names, kind, lab = B.tests(k)
        return [(B.batch(names), kind, lab, np.array(names))]
    if data == "lbnl":
        i, kind, world = B.tests(k)
        lab = np.zeros((len(i), B.J), np.int8)
        lab[kind == "bias", SA_TEMP] = 1
        return [(B.P.batch(i), kind, lab, world.astype(str))]
    out = []
    for b, kind, name in B.tests(k):
        n = len(b["ok"])
        out.append((b, np.full(n, kind), np.full((n, B.I.M), 0 if kind == "ideal" else -1, np.int8), np.full(n, name)))
    return out


def job(a):
    data, what, k = a
    p = KEEP / f"{data}_{what}_{k}.pkl"
    if p.exists():
        return f"{p.name} exists"
    t0, B = time.time(), get(data, what == "learned")
    tr, _ = B.worlds(k)
    fd = B.field(tr)
    if what == "vouch":
        M = {"VOUCH": bench.VouchMethod(fd, tr, OPT[data])}
    elif what == "classic":
        from caf.baselines.classic import CLASSIC
        M = {m.name: bench.Method(m, fd, tr, None, wait=2) for m in CLASSIC}
    else:
        from caf.baselines import learned as ln
        fd.faulty = bench.faulty_windows(B, k, tr, ln.Supervised.KINDS)
        g = [list(tr[i::4]) for i in range(4)]
        M = {f"{c.name} s{seed}": bench.Method(c(seed), fd, tr, g, wait=2) for seed in range(3) for c in (ln.UnivarAE, ln.GDN, ln.Supervised)}
    out = dict(kind=[], label=[], name=[], ok=[], peak={}, cuts={})
    for b, kind, lab, name in test_runs(data, B, k):
        out["kind"].append(kind), out["label"].append(lab), out["name"].append(name), out["ok"].append(b["ok"].sum(1))
        for n, m in M.items():
            for u, S in m.scores(b).items():
                out["peak"].setdefault((n, u), []).append(S.max(1))
    for n, m in M.items():
        for u in getattr(m, "uses", ("one",)):
            out["cuts"][n, u] = bench.cut_grid(m, u)
    out = dict(kind=np.concatenate(out["kind"]), label=np.concatenate(out["label"]), name=np.concatenate(out["name"]), ok=np.concatenate(out["ok"]), world=k,
               peak={q: np.concatenate(v) for q, v in out["peak"].items()}, cuts=out["cuts"])
    p.write_bytes(pickle.dumps(out))
    return f"{p.name}: {len(out['kind'])} test runs, {time.time() - t0:.0f} s"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("data", choices=tuple(OPT))
    ap.add_argument("what", choices=("vouch", "classic", "learned"))
    ap.add_argument("--procs", type=int, default=3)
    ar = ap.parse_args()
    from caf.data import fresh
    if not fresh.frozen():
        raise SystemExit("no tag freeze-1")
    if ar.data == "realdisp" and ar.what == "learned":
        raise SystemExit("REALDISP in E2 is shown with VOUCH and B1 to B4 only (plan 10, E2)")
    KEEP.mkdir(parents=True, exist_ok=True)
    n = {"hugadb": 11, "lbnl": 3, "realdisp": 17}[ar.data]                 # people with mixed recordings, kinds of equipment fault, people
    J = [(ar.data, ar.what, k) for k in range(n)]
    if ar.procs == 1:
        for j in J:
            print(job(j), flush=True)
    else:
        with ProcessPoolExecutor(ar.procs) as ex:
            for x in ex.map(job, J):
                print(x, flush=True)
