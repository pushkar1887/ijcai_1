"""X3: main 2x2 table on PAMAP2 (plan §10, X3). LOSO over subjects 101-108 (val = next subject).

Per fold: per-IMU CNN heads, the critic and the reconstruction baseline are trained on CLEAN training
subjects; calibration on the clean validation subject; the test subject is decoded clean and under 10
random fault schedules (7 families, about 20% coverage, bursts 10-120 s, half within +-10 s of a real
activity change, one IMU at a time). Natural NaN dropouts stay in as erasures.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x03_pamap2.py [--seeds 1] [--folds 101,102]
Per-fold JSON goes to caf/results/x03/folds/ (resumable); `--summary` rebuilds the tables.
"""
from __future__ import annotations

import argparse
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
from caf import pipe  # noqa: E402
from caf.data.pamap2 import ACT_IDS, ACTIVITIES, LOCOMOTION  # noqa: E402
from caf.data.splits import Normalizer, load_json  # noqa: E402

PROC = ROOT / "data" / "proc" / "pamap2"
OUT = ROOT / "caf" / "results" / "x03"
FS, WIN, HOP, K, M, C = 100, 256, 128, 12, 3, 6
FAMILIES = ("mimic", "stuck", "drift", "gain", "rotation", "saturation", "spikes")
H = math.log(1000)
N_SCHED = 10
LOCO_IDX = [i for i, a in enumerate(ACT_IDS) if ACTIVITIES[a] in LOCOMOTION]


def load_streams(ids):
    out = {}
    for i in ids:
        d = np.load(PROC / f"subject{i}.npz")
        out[i] = {"X": d["X"].astype(np.float32), "y": d["y"].astype(np.int16), "fs": FS}
    return out


def normalise(raw, train_ids):
    flat = np.concatenate([raw[i]["X"].reshape(len(raw[i]["X"]), -1) for i in train_ids])
    norm = Normalizer().fit(flat)
    return {i: {"X": norm.transform(r["X"].reshape(len(r["X"]), -1)).reshape(r["X"].shape).astype(np.float32),
                "y": r["y"], "fs": FS} for i, r in raw.items()}


def per_activity_auroc(lab, fw, pi, erased):
    from sklearn.metrics import roc_auc_score
    out = {}
    for name, sel in (("locomotion", np.isin(lab, LOCO_IDX)), ("static/other", (lab >= 0) & ~np.isin(lab, LOCO_IDX))):
        keep = sel[:, None] & ~erased
        y, sc = fw[keep], pi[keep]
        out[name] = float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else float("nan")
    return out


def run_fold(raw, fold_def, seed, log):
    test, val, train = fold_def["test"][0], fold_def["val"][0], fold_def["train"]
    streams = normalise(raw, train)                      # statistics from training subjects only
    t0 = time.time()
    fold = runner.fit_fold(streams, train, val, K, WIN, HOP, min_gap_s=30.0, seed=seed, log=log)
    X, y = streams[test]["X"], streams[test]["y"]
    rng = np.random.default_rng(1000 * seed + test)
    ch = pipe.sample_changes(y)
    res = {"subject": test, "seed": seed, "head_info": fold["head_info"], "critic_val_auroc": fold["critic_info"]["val_auroc"],
           "streams": {}}
    r, aux = runner.eval_stream(fold, X, y, [], H)
    n_steps = len(aux["lab"])
    res["streams"]["clean"] = r
    res["clean_steps"] = n_steps
    for k in range(N_SCHED):
        faults = pipe.schedule_faults(len(X), M, FS, FAMILIES, rng, ch, C)
        r, aux = runner.eval_stream(fold, X, y, faults, H)
        fam_auc = {}
        for name, o in aux["outs"].items():
            if "pi" not in o:
                continue
            r[name]["per_activity_AUROC"] = per_activity_auroc(aux["lab"], aux["fw"], o["pi"], aux["sc"]["erased"])
            fam_auc[name] = family_auroc(faults, aux, o["pi"])
        r["_families"] = fam_auc
        r["_faults"] = [f.to_dict() for f in faults]
        res["streams"][f"sched{k}"] = r
    log(f"  fold {test} seed {seed} done ({time.time() - t0:.0f} s)")
    return res


def family_auroc(faults, aux, pi):
    """Attribution AUROC per fault family: windows of that family's episodes vs all clean window-sensors."""
    from sklearn.metrics import roc_auc_score
    starts, fw, er = aux["starts"], aux["fw"], aux["sc"]["erased"]
    clean = ~fw & ~er
    out = {}
    for fam in FAMILIES:
        pos = np.zeros_like(fw)
        for f in faults:
            if f.family == fam:
                a = np.searchsorted(starts, f.start)
                b = np.searchsorted(starts, f.end - WIN, side="right")
                pos[a:b, f.sensor] = True
        pos &= ~er
        if pos.sum() == 0:
            continue
        y = np.r_[np.ones(pos.sum()), np.zeros(clean.sum())]
        out[fam] = float(roc_auc_score(y, np.r_[pi[pos], pi[clean]]))
    return out


# ------------------------------------------------------------------------------------------ summary
CELLS = ["clean-stable acc", "corrupted-stable acc", "clean-changing acc", "corrupted-changing acc", "macroF1", "risk@80%"]


def subject_table(results):
    """subject -> method -> cell -> mean over schedules (and seeds)."""
    tab = {}
    for r in results:
        s = r["subject"]
        for k, st in r["streams"].items():
            if k == "clean":
                continue
            for m, v in st.items():
                if m.startswith("_"):
                    continue
                for c in CELLS + ["attr_AUROC", "detect", "isolate", "delay_mean", "wrong_channel_alarms"]:
                    if c in v:
                        tab.setdefault(s, {}).setdefault(m, {}).setdefault(c, []).append(v[c])
    return {s: {m: {c: float(np.nanmean(x)) for c, x in d.items()} for m, d in ms.items()} for s, ms in tab.items()}


def bootstrap_diff(tab, a, b, cell, B=10000, seed=0):
    subs = sorted(tab)
    d = np.array([tab[s][a][cell] - tab[s][b][cell] for s in subs])
    rng = np.random.default_rng(seed)
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def summarize(results):
    tab = subject_table(results)
    subs = sorted(tab)
    methods = list(tab[subs[0]].keys())
    L = [f"X3 PAMAP2 LOSO, subjects {subs}, seeds {sorted({r['seed'] for r in results})}, {N_SCHED} fault schedules "
         f"per subject; h = log 1000; burst prior alpha = {pipe.ALPHA}, beta = {pipe.BETA} (a priori).",
         "Cells are labelled 1.28-s steps; 'changing' = first 8 labelled steps after a real activity change; "
         "'corrupted' = some IMU faulty in the window. Mean over subjects (subject = mean over schedules).", ""]
    hdr = f"{'method':<26}" + "".join(f"{c.replace(' acc', ''):>20}" for c in CELLS) + \
        f"{'attr AUROC':>12}{'detect':>8}{'isolate':>9}{'delay':>7}{'wrong-ch al.':>13}"
    L.append(hdr)
    for m in methods:
        row = f"{m:<26}" + "".join(f"{np.mean([tab[s][m][c] for s in subs]):>20.3f}" for c in CELLS)
        if "attr_AUROC" in tab[subs[0]][m]:
            row += "".join(f"{np.nanmean([tab[s][m][c] for s in subs]):>{w}.3f}" for c, w in
                           (("attr_AUROC", 12), ("detect", 8), ("isolate", 9)))
            row += f"{np.nanmean([tab[s][m]['delay_mean'] for s in subs]):>7.1f}"
            row += f"{np.nanmean([tab[s][m]['wrong_channel_alarms'] for s in subs]):>13.1f}"
        L.append(row)
    L.append("")
    best = "ERASE v3 (critic)"                    # main real-data variant, fixed in X2 before any X3 run
    for ref in ("Gated HMM fused", "Flags-only HMM (per sensor)", "Recon-FD (same decoder)", "HMM fused",
                "Vote L-of-M", "ERASE v3 (z+critic)"):
        if ref not in methods or ref == best:
            continue
        for c in ("corrupted-changing acc", "corrupted-stable acc", "clean-stable acc", "macroF1"):
            m_, lo, hi = bootstrap_diff(tab, best, ref, c)
            L.append(f"{best} - {ref:<24} {c:<24} {m_:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  (subject bootstrap, n = {len(subs)})")
        L.append("")
    # clean-stream false alarms (validity) per method
    L.append("Clean test streams: alarm events per IMU-hour (bound for h = log 1000 at 1.28-s steps: 2.81; criterion 1 "
             "fails above 2 x bound = 5.6)")
    for m in methods:
        ev = [r["streams"]["clean"][m].get("alarm_events") for r in results]
        if ev[0] is None:
            continue
        hours = sum(r["clean_steps"] for r in results) * HOP / FS / 3600 * M
        L.append(f"    {m:<26} {sum(ev) / hours:.2f} per IMU-hour  (total {sum(ev)} events over {hours:.1f} IMU-hours)")
    L.append("")
    # per-activity attribution
    L.append("Attribution AUROC by activity type (expected: locomotion >= 0.85, static 0.6-0.75):")
    for m in methods:
        vals = {}
        for r in results:
            for k, st in r["streams"].items():
                if k != "clean" and m in st and "per_activity_AUROC" in st[m]:
                    for a, v in st[m]["per_activity_AUROC"].items():
                        vals.setdefault(a, []).append(v)
        if vals:
            L.append(f"    {m:<26} " + "  ".join(f"{a} {np.nanmean(v):.3f}" for a, v in vals.items()))
    L.append("")
    L.append("Attribution AUROC by fault family:")
    for m in methods:
        vals = {}
        for r in results:
            for k, st in r["streams"].items():
                if k != "clean" and m in st.get("_families", {}):
                    for a, v in st["_families"][m].items():
                        vals.setdefault(a, []).append(v)
        if vals:
            L.append(f"    {m:<26} " + "  ".join(f"{a} {np.nanmean(v):.2f}" for a, v in sorted(vals.items())))
    L.append("")
    hv = np.array([[h["val_acc"] for h in r["head_info"]] for r in results])
    L.append(f"head val acc (hand, chest, ankle), mean over folds: {hv.mean(0).round(3).tolist()}")
    cv = np.array([r["critic_val_auroc"] for r in results])
    L.append(f"critic val AUROC aligned vs >= 30 s misaligned (hand, chest, ankle): {cv.mean(0).round(3).tolist()}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x03_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        splits = load_json(PROC / "splits.json")
        raw = load_streams(splits["all_ids"])
        want = [int(x) for x in args.folds.split(",") if x] or None
        for seed in range(args.seeds):
            for fd in splits["folds"]:
                s = fd["test"][0]
                if want and s not in want:
                    continue
                path = OUT / "folds" / f"fold{s}_seed{seed}.json"
                if path.exists():
                    log(f"skip {path.name} (exists)")
                    continue
                log(f"fold test={s} val={fd['val'][0]} seed={seed}")
                res = run_fold(raw, fd, seed, log)
                with open(path, "w") as fh:
                    json.dump(res, fh, default=float)
    results = [json.loads(p.read_text()) for p in sorted((OUT / "folds").glob("fold*_seed*.json"))]
    txt = summarize(results)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
