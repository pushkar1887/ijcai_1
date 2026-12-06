"""Tennessee Eastman Process, extended data of Rieth et al. (2017), Harvard Dataverse
DOI 10.7910/DVN/6C3JR1 (public-domain dedication).

Facts from the dataset description:
- 55 columns: faultNumber (0 = normal, 1-20), simulationRun (1-500), sample, 52 process variables
  (xmeas_1..41, xmv_1..11), sampled every 3 minutes.
- Training runs: 500 samples (25 h), fault introduced 1 h in  -> onset index 20.
  Testing runs : 960 samples (48 h), fault introduced 8 h in  -> onset index 160.
- Training and testing seeds do not overlap (so runs are independent across splits).

Channels for ERASE are unit-level variable groups, linked by mass and energy balances.
The composition analysers (xmeas_23..41) update every 6 or 15 minutes (sample-and-hold), so a
flat stretch there is normal behaviour, not a stuck sensor.
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

ONSET = {"train": 20, "test": 160}
FILES = {"train": ("TEP_FaultFree_Training.RData", "TEP_Faulty_Training.RData"),
         "test": ("TEP_FaultFree_Testing.RData", "TEP_Faulty_Testing.RData")}
VARS = [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)]
GROUPS = {
    "feed": ["xmeas_1", "xmeas_2", "xmeas_3", "xmeas_4", "xmeas_6", "xmv_1", "xmv_2", "xmv_3", "xmv_4"],
    "reactor": ["xmeas_7", "xmeas_8", "xmeas_9", "xmeas_21", "xmv_10"],
    "separator": ["xmeas_11", "xmeas_12", "xmeas_13", "xmeas_14", "xmeas_22", "xmv_7", "xmv_11"],
    "stripper": ["xmeas_15", "xmeas_16", "xmeas_17", "xmeas_18", "xmeas_19", "xmv_8", "xmv_9"],
    "compressor_purge": ["xmeas_5", "xmeas_10", "xmeas_20", "xmv_5", "xmv_6"],
    "analysers": [f"xmeas_{i}" for i in range(23, 42)],
}
assert sorted(sum(GROUPS.values(), [])) == sorted(VARS), "groups must partition the 52 variables"
GROUP_INDEX = {g: [VARS.index(v) for v in vs] for g, vs in GROUPS.items()}


LENGTH = {"train": 500, "test": 960}


def _read_head(path, n_rows):
    """Read the first n_rows rows as a dict of numpy columns (polars backend: no pandas
    consolidation copy, which needs ~2x memory on the 9.6M-row test file)."""
    import pyreadr
    res = pyreadr.read_r(str(path), output_format="polars", row_limit=int(n_rows))
    df = next(iter(res.values()))
    return {c: df[c].to_numpy() for c in ["faultNumber", "simulationRun", "sample"] + VARS}


def convert_split(raw_dir, split, n_runs=50):
    """Load one split (fault-free + faulty files), keep runs 1..n_runs of every fault.

    The files are stored run-major (run 1: faults 1..20, run 2: ...), so runs 1..n_runs are the
    first n_runs * n_faults * T rows; only that block is read. The block is verified after loading.
    Returns X (N, T, 52) float32, fault (N,) int, run (N,) int, onset (int).
    """
    T = LENGTH[split]
    Xs, faults, runs = [], [], []
    for fname, n_faults in zip(FILES[split], (1, 20)):
        cols = _read_head(Path(raw_dir) / fname, n_runs * n_faults * T)
        f, r, s = (cols[k].astype(int) for k in ("faultNumber", "simulationRun", "sample"))
        assert r.max() <= n_runs and len(np.unique(r)) == n_runs, "unexpected row order (runs)"
        data = np.stack([cols[v] for v in VARS], 1).astype(np.float32)
        del cols
        order = np.lexsort((s, r, f))                     # fault, then run, then sample
        f, r, s, data = f[order], r[order], s[order], data[order]
        blocks = data.reshape(-1, T, len(VARS))
        fb, rb, sb = f.reshape(-1, T), r.reshape(-1, T), s.reshape(-1, T)
        assert (fb == fb[:, :1]).all() and (rb == rb[:, :1]).all(), "a block mixes runs or faults"
        assert (sb == np.arange(1, T + 1)).all(), "samples are not 1..T within a block"
        Xs.append(blocks)
        faults.append(fb[:, 0])
        runs.append(rb[:, 0])
        del data
        gc.collect()
    return np.concatenate(Xs), np.concatenate(faults), np.concatenate(runs), ONSET[split]


def onset_check(X, fault, onset, fault_id=1, z=3.0):
    """Data-driven check of the documented onset: first index where the mean |z-score| of
    fault_id runs (vs. fault-free runs) exceeds the fault-free level by z standard errors."""
    ref = X[fault == 0]
    mu, sd = ref.mean((0, 1)), ref.std((0, 1)) + 1e-9
    score = lambda A: np.abs((A - mu) / sd).mean(-1)          # (runs, T)
    base = score(ref)
    f = score(X[fault == fault_id])
    thr = base.mean(0) + z * base.std(0) / np.sqrt(len(base)) + z * f.std(0) / np.sqrt(len(f))
    hit = f.mean(0) > thr
    run = np.convolve(hit.astype(int), np.ones(5, int), mode="valid") == 5   # 5 samples in a row
    idx = np.flatnonzero(run)
    return int(idx[0]) if len(idx) else -1
