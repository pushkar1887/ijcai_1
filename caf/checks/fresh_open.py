"""Stage 2, step 1: open every fresh file with its loader (caf/data/fresh.py) after the freeze. Shapes, missing values, units, counts against the
documentation (plan 7.2 and 7.4). Nothing is scored here.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\fresh_open.py [--workers 6]      -> caf/results/stage2/open_check.txt
"""
import argparse
import glob
import os
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

G0 = 9.81


def imu_stats(X):
    """X (T, units, 6): NaN share, median length of acceleration per unit (about g if the units are m/s2), median rotation speed (rad/s)."""
    a = np.sqrt((X[..., :3] ** 2).sum(-1))
    w = np.sqrt((X[..., 3:] ** 2).sum(-1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(np.isnan(X).mean()), np.nanmedian(a, 0), np.nanmedian(w, 0)


def one(job):
    from caf.data import fresh as f
    kind, arg = job
    try:
        if kind == "dsads":
            X, y = f.dsads(arg)
            nan, a, w = imu_stats(X)
            return kind, arg, dict(T=len(X), units=X.shape[1], nan=nan, acc=a, gyro=w, classes=len(set(y)))
        if kind == "hugadb":
            X, y = f.hugadb(arg)
            nan, a, w = imu_stats(X)
            return kind, arg, dict(T=len(X), units=X.shape[1], nan=nan, acc=a, gyro=w, classes=len(set(y)))
        if kind == "realdisp":
            X, y = f.realdisp(arg)
            nan, a, w = imu_stats(X)
            return kind, arg, dict(T=len(X), units=X.shape[1], nan=nan, acc=a, gyro=w, classes=len(set(y) - {0}))
        if kind == "lbnl":
            X, on, t = f.lbnl(arg)
            return kind, arg, dict(T=len(X), cols=X.shape[1], nan=float(np.isnan(X).mean()), on=float(on.mean()),
                                   oa=(float(np.nanmin(X[:, 3])), float(np.nanmax(X[:, 3]))), days=float((t[-1] - t[0]) / np.timedelta64(1, "D")))
        if kind == "3w":
            X, cols, y, well = f.w3(arg)
            return kind, arg, dict(T=len(X), cols=len(cols), nan=float(np.isnan(X).mean()), well=well, labelled=float(np.isfinite(y).mean()))
        if kind == "vtac":
            x = f.vtac(*arg)
            have = tuple(v is not None for v in x)
            return kind, arg, dict(have=have, lens=tuple(len(v) for v in x if v is not None), nan=float(np.mean([np.isnan(v).mean() for v in x if v is not None])) if any(have) else 1.0)
        if kind == "mmtep":
            Z, live, N = f.mmtep(*arg)
            return kind, arg, dict(shape=Z.shape, normal=N.shape, live=live.tolist(), nan=float(np.isnan(Z).mean() + np.isnan(N).mean()))
    except Exception as e:                                                  # report every failure, stop at none
        return kind, arg, dict(error=f"{type(e).__name__}: {e}")
    raise ValueError(kind)


def jobs():
    import zipfile
    from caf.data import fresh as f
    J = [("dsads", p) for p in f.DSADS["people"]]
    J += [("hugadb", n) for n in sorted(zipfile.ZipFile(f.RAW / "hugadb" / "hugadb_v1.zip").namelist()) if n.startswith("Data/HuGaDB_v1_")]
    J += [("realdisp", n) for n in sorted(zipfile.ZipFile(f.RAW / "realdisp" / "realdisp.zip").namelist()) if n.endswith(".log")]
    J += [("lbnl", n) for n in sorted(zipfile.ZipFile(f.RAW / "lbnl" / "sdahu.zip").namelist()) if n.endswith(".csv")]
    J += [("3w", str(Path(p).relative_to(f.RAW / "3w" / "dataset")).replace("\\", "/")) for p in sorted(glob.glob(str(f.RAW / "3w" / "dataset" / "*" / "WELL-*.parquet")))]
    J += [("vtac", (r["record"], r["event"])) for r in f.vtac_index()]
    J += [("mmtep", (m, k)) for m in (1,) + f.MMTEP["modes"] for k in f.MMTEP["faults"]]
    return J


def report(R):
    from caf.data import fresh as f
    by = {}
    for kind, arg, d in R:
        by.setdefault(kind, []).append((arg, d))
    L = [__doc__.splitlines()[0], ""]
    errs = [(k, a, d["error"]) for k, v in by.items() for a, d in v if "error" in d]
    L.append(f"files opened: {len(R)}, failed: {len(errs)}")
    L += [f"  FAILED {k} {a}: {e}" for k, a, e in errs[:40]]
    ok = {k: [(a, d) for a, d in v if "error" not in d] for k, v in by.items()}

    def imu(k, name):
        v = ok.get(k, [])
        if not v:
            return
        acc = np.array([d["acc"] for _, d in v])
        gy = np.array([d["gyro"] for _, d in v])
        L.append(f"\n{name}: {len(v)} recordings, {sum(d['T'] for _, d in v):,} samples, {v[0][1]['units']} units, missing share {np.mean([d['nan'] for _, d in v]):.4f}, "
                 f"activities per recording {min(d['classes'] for _, d in v)} to {max(d['classes'] for _, d in v)}")
        L.append(f"  median length of acceleration per unit, m/s2 (g = 9.81): " + " ".join(f"{x:.2f}" for x in np.nanmedian(acc, 0)))
        L.append(f"  median rotation speed per unit, rad/s: " + " ".join(f"{x:.2f}" for x in np.nanmedian(gy, 0)))
        far = [(a, np.round(d["acc"], 1).tolist()) for a, d in v if np.nanmax(np.abs(d["acc"] - G0)) > 3]
        L.append(f"  recordings with a unit whose median acceleration is more than 3 m/s2 away from g: {len(far)}" + (f", e.g. {far[:3]}" if far else ""))
    imu("dsads", "DSADS")
    imu("hugadb", "HuGaDB")
    lab = f.hugadb_labels()
    names = {a for a, _ in by.get("hugadb", [])}
    listed = set(lab)
    k = Counter(int((v == 1).sum()) for n, v in lab.items() if n in names)
    L.append(f"  label table: {len(listed)} rows, {len(listed - names)} not among the files; listed files by number of corrupted gyroscopes: {dict(sorted(k.items()))}; "
             f"files not listed (healthy): {len(names - listed)}; cells left empty: {int(sum((v == -1).sum() for v in lab.values()))}")
    imu("realdisp", "REALDISP")
    kinds = Counter(a.split("_", 1)[1].split(".")[0].rstrip("0123456789") for a, _ in ok.get("realdisp", []))
    L.append(f"  recordings by placement: {dict(kinds)}")
    v = ok.get("lbnl", [])
    if v:
        L.append(f"\nLBNL: {len(v)} cases, rows {sorted({d['T'] for _, d in v})}, columns {v[0][1]['cols']}, days {sorted({round(d['days']) for _, d in v})}, "
                 f"missing share {np.mean([d['nan'] for _, d in v]):.5f}, fan running share {min(d['on'] for _, d in v):.3f} to {max(d['on'] for _, d in v):.3f}")
        L.append("  outdoor air temperature range per case (deg F): " + "; ".join(f"{a.split('/')[-1][:-11]} {d['oa'][0]:.0f}..{d['oa'][1]:.0f}" for a, d in v))
    v = ok.get("3w", [])
    if v:
        cls = Counter(a.split("/")[0] for a, _ in v)
        L.append(f"\n3W real recordings: {len(v)} from {len({d['well'] for _, d in v})} wells, classes {dict(sorted(cls.items(), key=lambda x: int(x[0])))}, "
                 f"columns {sorted({d['cols'] for _, d in v})}, samples {sum(d['T'] for _, d in v):,}, missing share {np.mean([d['nan'] for _, d in v]):.3f}, labelled share {np.mean([d['labelled'] for _, d in v]):.3f}")
    v = ok.get("vtac", [])
    if v:
        idx = {(r["record"], r["event"]): r for r in f.vtac_index()}
        tr = [a for a, _ in v if idx[a]["true"]]
        split = Counter((idx[a]["split"], idx[a]["true"]) for a, _ in v)
        L.append(f"\nVTaC: {len(v)} alarms from {len({a[0] for a, _ in v})} records; true alarms {len(tr)} from {len({a[0] for a in tr})} records; by split and truth {dict(sorted(split.items()))}")
        have = np.array([d["have"] for _, d in v])
        L.append(f"  channel present (ecg0, ecg1, pressure, finger pulse): " + " ".join(f"{x:.3f}" for x in have.mean(0)) + f"; lengths {sorted({x for _, d in v for x in d['lens']})}; "
                 f"missing share inside present channels {np.mean([d['nan'] for _, d in v]):.4f}")
    v = ok.get("mmtep", [])
    if v:
        for m in (1,) + f.MMTEP["modes"]:
            w = [d for a, d in v if a[0] == m]
            if w:
                live = np.array([x for d in w for x in d["live"]])
                L.append(f"{'' if m != 1 else chr(10)}multi-mode TEP mode {m}{' (development)' if m == 1 else ''}: {len(w)} faults, run blocks {sorted({d['shape'] for d in w})}, normal stretch {sorted({d['normal'] for d in w})}, "
                         f"runs running the full 24 h after the fault {np.mean(live == 24):.3f}, missing share {np.mean([d['nan'] for d in w]):.4f}")
    return "\n".join(L)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ar = ap.parse_args()
    from caf.data import fresh
    if not fresh.frozen():
        raise SystemExit("the tag freeze-1 does not exist: fresh data stay closed")
    t0, J = time.time(), jobs()
    with ProcessPoolExecutor(ar.workers) as ex:
        R = list(ex.map(one, J, chunksize=8))
    txt = report(R) + f"\n\n{len(J)} files in {time.time() - t0:.0f} s"
    out = ROOT / "caf" / "results" / "stage2" / "open_check.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(txt + "\n", encoding="utf-8")
    print(txt)
