"""X5: the redundancy ladder on real sensors (plan §10, X5), PAMAP2 half (the TEP half waits for X8).

Every IMU subset (M = 1, 2, 3) of each LOSO test subject is decoded under concurrent faults: e silent
faults (mimic: a plausible segment of the same IMU from >= 60 s away, unflagged) and s flagged faults (NaN
dropout, an erasure), on distinct IMUs, in 60-s episodes (about 47 steps), with 2e + s on both sides of M.
The pairwise critic makes subsets exact: a subset only restricts the partner set (no retraining).

Registered expectations (plan X5): M = 1 cannot detect a silent fault; M = 2 detects (DEFER-INCONSISTENT)
but isolation is near chance; M = 3 isolates (>= 0.8) and abstains at e = 1, s = 1 (2e + s = M).

Run from D:\\ijcai (after X4, which caches the fold models):  .venv\\Scripts\\python -I caf\\exp\\x05_ladder.py
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import runner  # noqa: E402
import x03_pamap2 as x3  # noqa: E402
import x04_unseen as x4  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data import inject  # noqa: E402
from caf.data.splits import load_json  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import DECISIONS, decide, erase_v3  # noqa: E402

OUT = ROOT / "caf" / "results" / "x05"
H = x3.H
TAU = 0.9
EP_S, N_EP = 60.0, 8
CONFIGS = {1: [(1, 0), (0, 1)], 2: [(1, 0), (0, 1), (1, 1)], 3: [(1, 0), (0, 1), (1, 1), (0, 2), (2, 0)]}
IMU = ("hand", "chest", "ankle")


def episode_faults(T, rng, changes, sensors, e, s, fs=x3.FS):
    """N_EP non-overlapping 60-s episodes; in each, e random sensors of `sensors` mimic and s others drop out."""
    L = int(EP_S * fs)
    faults, used = [], []
    tries = 0
    while len([u for u in used]) < N_EP and tries < 5000:
        tries += 1
        if len(changes) and rng.random() < 0.5:
            st = int(np.clip(int(rng.choice(changes)) + rng.integers(-10 * fs, 10 * fs + 1), 0, T - L))
        else:
            st = int(rng.integers(0, T - L))
        if any(st < b + 5 * fs and a < st + L + 5 * fs for a, b in used):
            continue
        pick = rng.permutation(sensors)
        ok = True
        new = []
        for m in pick[:e]:
            p = inject.draw_params("mimic", rng, fs, st, L, T)
            if p is None:
                ok = False
                break
            new.append(inject.Fault("mimic", int(m), st, st + L, p))
        for m in pick[e:e + s]:
            new.append(inject.Fault("dropout", int(m), st, st + L, {"seed": 0}))
        if not ok:
            continue
        faults += new
        used.append((st, st + L))
    return faults


def decode_subset(fold, sc, crit, S):
    """Decoders on the sensor subset S (list of indices)."""
    S = list(S)
    s = sc["s"][:, S]
    fl = sc["flagged"][:, S]
    A, nu = fold["A"], fold["nu"]
    out = {"HMM fused": hmm.forward(np.prod(s, 1), A, nu)}
    f = fl.astype(float)[..., None]
    out["Flags-only HMM"] = hmm.forward(np.prod((1 - f) * s + f, 1), A, nu)
    if len(S) >= 3:
        out["Vote L-of-M"] = pipe.vote(pipe.per_sensor_hmm(s, A, nu))
    pl = crit[:, S][:, :, S]
    o = erase_v3(s[None], A, H, prior=nu, alpha=pipe.ALPHA, beta=pipe.BETA, pi_exo=fl.astype(float)[None],
                 use_z=False, pair_loge=pl[None])
    v3 = {"belief": o["belief"][0], "pi": o["pi"][0], "Gamma": o["Gamma"][0]}
    out["ERASE v3 (critic)"] = v3["belief"]
    return out, v3


def run_fold(raw, fd, log):
    t0 = time.time()
    fold, streams = x4.get_fold(raw, fd, log)
    test = fd["test"][0]
    X, y = streams[test]["X"], streams[test]["y"]
    ch = pipe.sample_changes(y)
    rng = np.random.default_rng(5000 + test)
    res = {"subject": test, "cells": []}
    for Msub in (1, 2, 3):
        for e, s_ in CONFIGS[Msub]:
            for S in itertools.combinations(range(3), Msub):
                faults = episode_faults(len(X), rng, ch, list(S), e, s_)
                Xf, mask = inject.inject(X, faults)
                W, nanfrac, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
                fw = pipe.window_mask(mask, starts, x3.WIN)
                sc = runner.score_windows(fold, W, nanfrac)
                crit, _ = runner.detector_loge(fold, sc)
                beliefs, v3 = decode_subset(fold, sc, crit, S)
                # episode steps (any sensor of S faulty) with a label
                ep = fw[:, list(S)].any(-1) & (lab >= 0)
                silent = np.zeros(fw.shape, bool)
                for f in faults:
                    if f.family == "mimic":
                        a = np.searchsorted(starts, f.start)
                        b = np.searchsorted(starts, f.end - x3.WIN, side="right")
                        silent[a:b, f.sensor] = True
                row = {"M": Msub, "e": e, "s": s_, "subset": [IMU[i] for i in S], "n_ep_steps": int(ep.sum()),
                       "acc": {k: float((b.argmax(-1)[ep] == lab[ep]).mean()) if ep.any() else float("nan")
                               for k, b in beliefs.items()}}
                # alarms of v3 on the subset: detection and isolation of the silent faulty sensors
                G = v3["Gamma"] >= H
                Sl = list(S)
                det = iso = iso_tie = n_al = n_sil = 0
                first = []                                   # (faulty IMU, alarmed IMUs at the first alarm)
                for f in faults:
                    if f.family != "mimic":
                        continue
                    n_sil += 1
                    j = Sl.index(f.sensor)
                    a = np.searchsorted(starts, f.start)
                    b = np.searchsorted(starts, f.end - x3.WIN, side="right")
                    det += int(G[a:b, j].any())
                    anyal = np.flatnonzero(G[a:b].any(-1))
                    if anyal.size:
                        n_al += 1
                        t1 = a + anyal[0]
                        iso += int(G[t1, j] and G[t1].sum() == 1)
                        if G[t1, j] and G[t1].sum() > 1:     # tie: credit 1 / (number alarmed)
                            iso_tie += 1.0 / G[t1].sum()
                        first.append((IMU[f.sensor], [IMU[Sl[k]] for k in np.flatnonzero(G[t1])]))
                row.update(detect=det / n_sil if n_sil else float("nan"),
                           isolate=iso / n_al if n_al else float("nan"),
                           isolate_ties_split=(iso + iso_tie) / n_al if n_al else float("nan"), alarmed=n_al,
                           first_alarms=first)
                code, sens = decide(v3["belief"], v3["pi"] >= 0.5, TAU, M=Msub)
                pred = v3["belief"].argmax(-1)
                row["E7"] = {DECISIONS[k]: float((code[ep] == k).mean()) if ep.any() else float("nan") for k in range(4)}
                em = ep & (code == 0)
                row["E7"]["acc|EMIT"] = float((pred[em] == lab[em]).mean()) if em.any() else float("nan")
                ds = ep & (code == 1)
                row["E7"]["DEFER-SENSOR names a silent faulty sensor"] = float(
                    np.mean([silent[t, Sl[sens[t]]] for t in np.flatnonzero(ds)])) if ds.any() else float("nan")
                res["cells"].append(row)
    log(f"  fold {test} done ({time.time() - t0:.0f} s)")
    return res


def summarize(results):
    L = [f"X5 PAMAP2 ladder, LOSO subjects {[r['subject'] for r in results]}; {N_EP} episodes of {EP_S:.0f} s per "
         f"stream; e silent (mimic) + s flagged (dropout) IMUs per episode; h = log 1000, tau = {TAU}.",
         "Accuracy on labelled episode steps; detection / isolation of the silent faulty IMU by the critic's alarms "
         "(isolation among alarmed episodes; ties = failure, 'split' gives 1/k credit); E7 shares on episode steps.",
         ""]
    keys = sorted({(c["M"], c["e"], c["s"]) for r in results for c in r["cells"]})
    methods = list(results[0]["cells"][0]["acc"].keys())
    meths3 = list(next(c for c in results[0]["cells"] if c["M"] == 3)["acc"].keys())
    hdr = f"{'M':>2} {'e':>2} {'s':>2} {'2e+s vs M':>10} | " + " ".join(f"{m[:14]:>14}" for m in meths3) + \
        " | detect isolate (split) | EMIT acc|EMIT D-SENS D-INCO D-AMBI"
    L.append(hdr)
    for (M, e, s) in keys:
        cells = [c for r in results for c in r["cells"] if (c["M"], c["e"], c["s"]) == (M, e, s)]
        rel = "<" if 2 * e + s < M else ("=" if 2 * e + s == M else ">")
        accs = " ".join(f"{np.nanmean([c['acc'].get(m, np.nan) for c in cells]):>14.3f}" if m in cells[0]['acc']
                        else f"{'-':>14}" for m in meths3)
        det = np.nanmean([c["detect"] for c in cells])
        iso = np.nanmean([c["isolate"] for c in cells])
        isp = np.nanmean([c["isolate_ties_split"] for c in cells])
        e7 = [np.nanmean([c["E7"][k] for c in cells]) for k in ("EMIT", "acc|EMIT", "DEFER-SENSOR",
                                                                  "DEFER-INCONSISTENT", "DEFER-AMBIGUOUS")]
        L.append(f"{M:>2} {e:>2} {s:>2} {rel:>10} | {accs} | {det:6.2f} {iso:7.2f} ({isp:4.2f}) | "
                 + " ".join(f"{v:5.2f}" for v in e7))
    L.append("")
    L.append("By subset (M = 2, e = 1, s = 0): isolation of the silent IMU, split ties")
    for sub in sorted({tuple(c["subset"]) for r in results for c in r["cells"] if c["M"] == 2}):
        cells = [c for r in results for c in r["cells"] if c["M"] == 2 and c["e"] == 1 and c["s"] == 0
                 and tuple(c["subset"]) == sub]
        L.append(f"    {'+'.join(sub):<14} detect {np.nanmean([c['detect'] for c in cells]):.2f}  "
                 f"isolate {np.nanmean([c['isolate'] for c in cells]):.2f}  split {np.nanmean([c['isolate_ties_split'] for c in cells]):.2f}")
    L.append("")
    L.append("M = 2, e = 1, s = 0: first alarm given which IMU is faulty (criterion 2 check). A position bias shows")
    L.append("as one IMU alarming first whichever is faulty; genuine evidence as the faulty IMU alarming first in both.")
    for sub in sorted({tuple(c["subset"]) for r in results for c in r["cells"] if c["M"] == 2}):
        tab = {}
        for r in results:
            for c in r["cells"]:
                if c["M"] == 2 and c["e"] == 1 and c["s"] == 0 and tuple(c["subset"]) == sub:
                    for fz, al in c.get("first_alarms", []):
                        key = "both" if len(al) > 1 else ("faulty" if al == [fz] else "other")
                        tab.setdefault(fz, {"faulty": 0, "other": 0, "both": 0})[key] += 1
        L.append(f"    {'+'.join(sub):<14} " + "   ".join(
            f"faulty={fz}: first alarm on faulty {v['faulty']}, on other {v['other']}, both {v['both']}"
            for fz, v in sorted(tab.items())))
    return "\n".join(L)


def main():
    global OUT
    smoke = "--smoke" in sys.argv           # one cached fold, separate output folder
    if smoke:
        OUT = OUT / "smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x05_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    splits = load_json(x3.PROC / "splits.json")
    raw = x3.load_streams(splits["all_ids"])
    results = []
    for fd in splits["folds"][:1] if smoke else splits["folds"]:
        path = OUT / f"fold{fd['test'][0]}.json"
        if path.exists():
            results.append(json.loads(path.read_text()))
            continue
        log(f"fold test={fd['test'][0]}")
        r = run_fold(raw, fd, log)
        path.write_text(json.dumps(r, default=float))
        results.append(r)
    txt = summarize(results)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
