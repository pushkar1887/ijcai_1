"""X4: fault types never seen in training (plan §10, X4), PAMAP2 half (the CinC half waits for X6).

Set A = {mimic, stuck, spikes}; set B = {drift, gain, rotation, saturation, axis_swap, noise_burst}.
- Supervised fault model (plan E4 'supervised'): logistic regression on per-window features
  [CUSUM Gamma of the critic, pairwise-min critic log e, reconstruction log e, z log e, exogenous flag,
  log SD, log mean |diff|], trained on SET-A faults injected into the validation subject.
- Label-free: ERASE v3 (critic) posterior pi; it never sees a fault.
- Reconstruction baseline: Recon-FD posterior pi (trained on clean data).
Scored on the test subject under 5 set-A and 5 set-B schedules: attribution AUROC (window-sensor level)
overall and per family, and isolation per family.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x04_unseen.py
Fold models are cached in data/proc/models/ and reused by X5.
"""
from __future__ import annotations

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
from caf import pipe  # noqa: E402
from caf.data.splits import load_json  # noqa: E402

OUT = ROOT / "caf" / "results" / "x04"
CACHE = ROOT / "data" / "proc" / "models"
SET_A = ("mimic", "stuck", "spikes")
SET_B = ("drift", "gain", "rotation", "saturation", "axis_swap", "noise_burst")
N_SCHED = 5
H = x3.H
SEED = 0


def get_fold(raw, fd, log):
    test, val, train = fd["test"][0], fd["val"][0], fd["train"]
    streams = x3.normalise(raw, train)
    fold = runner.fold_cached(CACHE / f"pamap2_seed{SEED}_fold{test}.pt",
                              lambda: runner.fit_fold(streams, train, val, x3.K, x3.WIN, x3.HOP, 30.0, seed=SEED, log=log))
    return fold, streams


def features(fold, X, y, faults):
    """Per window-sensor features and labels for one (possibly faulty) stream."""
    Xf, mask = pipe.inject.inject(X, faults) if faults else (X, np.zeros(X.shape[:2], bool))
    W, nanfrac, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
    fw = pipe.window_mask(mask, starts, x3.WIN)
    sc = runner.score_windows(fold, W, nanfrac)
    crit, rec = runner.detector_loge(fold, sc)
    outs = pipe.run_decoders(sc["s"], fold["A"], fold["nu"], sc["flagged"], H,
                             z_cal=(fold["cal_z"], fold["cal_groups"], sc["groups"]), critic_le=crit, recon_le=rec,
                             which={"ERASE v3 (critic)", "ERASE v3 (z)", "Recon-FD (same decoder)"},
                             z_temper=fold["temper"]["z"][0], erased=sc["erased"])
    cmin = np.where(np.isnan(crit).all(-1), 0.0, np.nanmin(np.where(np.isnan(crit).all(-1, keepdims=True), 0.0, crit), -1))
    sd = np.log(W.std(-1).mean(-1) + 1e-6)
    mad = np.log(np.abs(np.diff(W, axis=-1)).mean(-1).mean(-1) + 1e-6)
    F = np.stack([outs["ERASE v3 (critic)"]["Gamma"], cmin, rec, outs["ERASE v3 (z)"]["loge"],
                  sc["flagged"].astype(float), sd, mad], -1)                      # (n, M, 7)
    return dict(F=F, fw=fw, starts=starts, lab=lab, erased=sc["erased"], outs=outs, faults=faults)


def fam_masks(d, families):
    out = {}
    for fam in families:
        pos = np.zeros_like(d["fw"])
        for f in d["faults"]:
            if f.family == fam:
                a = np.searchsorted(d["starts"], f.start)
                b = np.searchsorted(d["starts"], f.end - x3.WIN, side="right")
                pos[a:b, f.sensor] = True
        out[fam] = pos & ~d["erased"]
    return out


def auroc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def episode_isolation(d, name, fam):
    """Of the episodes of `fam` with any alarm (method `name`), fraction whose first alarm names the faulty
    sensor alone."""
    G = d["outs"][name]["Gamma"] >= H
    hits, n = 0, 0
    for f in d["faults"]:
        if f.family != fam:
            continue
        a = np.searchsorted(d["starts"], f.start)
        b = np.searchsorted(d["starts"], f.end - x3.WIN, side="right")
        anyal = np.flatnonzero(G[a:b].any(-1))
        if anyal.size:
            n += 1
            t1 = a + anyal[0]
            hits += int(G[t1, f.sensor] and G[t1].sum() == 1)
    return hits, n


def run_fold(raw, fd, log):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    fold, streams = get_fold(raw, fd, log)
    test, val = fd["test"][0], fd["val"][0]
    rng = np.random.default_rng(4000 + test)
    M, C, FS = x3.M, x3.C, x3.FS
    # supervised model: set-A faults in the validation subject
    Xv, yv = streams[val]["X"], streams[val]["y"]
    chv = pipe.sample_changes(yv)
    tr = [features(fold, Xv, yv, pipe.schedule_faults(len(Xv), M, FS, SET_A, rng, chv, C)) for _ in range(3)]
    Ftr = np.concatenate([d["F"][~d["erased"]] for d in tr])
    ytr = np.concatenate([d["fw"][~d["erased"]] for d in tr])
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit((Ftr - mu) / sd, ytr)
    # test subject: set A (seen family types) and set B (never seen)
    X, y = streams[test]["X"], streams[test]["y"]
    ch = pipe.sample_changes(y)
    res = {"subject": test, "coef": clf.coef_[0].tolist(), "sets": {}}
    for set_name, fams in (("A", SET_A), ("B", SET_B)):
        scores = {k: {"y": [], "s": []} for k in ("supervised (trained on A)", "ERASE v3 (critic), label-free",
                                                  "Recon-FD")}
        per_fam = {fam: {k: {"pos": [], "neg": []} for k in scores} for fam in fams}
        iso = {fam: {"ERASE v3 (critic)": [0, 0], "Recon-FD (same decoder)": [0, 0]} for fam in fams}
        for _ in range(N_SCHED):
            d = features(fold, X, y, pipe.schedule_faults(len(X), M, FS, fams, rng, ch, C))
            keep = ~d["erased"]
            Fz = ((d["F"] - mu) / sd).reshape(-1, d["F"].shape[-1])
            ps = clf.predict_proba(Fz)[:, 1].reshape(d["F"].shape[:2])
            sc = {"supervised (trained on A)": ps, "ERASE v3 (critic), label-free": d["outs"]["ERASE v3 (critic)"]["pi"],
                  "Recon-FD": d["outs"]["Recon-FD (same decoder)"]["pi"]}
            clean = ~d["fw"] & keep
            fm = fam_masks(d, fams)
            for k, v in sc.items():
                scores[k]["y"].append(d["fw"][keep])
                scores[k]["s"].append(v[keep])
                for fam in fams:
                    per_fam[fam][k]["pos"].append(v[fm[fam]])
                    per_fam[fam][k]["neg"].append(v[clean])
            for fam in fams:
                for name in iso[fam]:
                    h_, n_ = episode_isolation(d, name, fam)
                    iso[fam][name][0] += h_
                    iso[fam][name][1] += n_
        out = {"overall": {k: auroc(np.concatenate(v["y"]), np.concatenate(v["s"])) for k, v in scores.items()},
               "per_family": {}, "isolation": {}}
        for fam in fams:
            out["per_family"][fam] = {}
            for k, v in per_fam[fam].items():
                pos, neg = np.concatenate(v["pos"]), np.concatenate(v["neg"])
                out["per_family"][fam][k] = auroc(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]) \
                    if len(pos) else float("nan")
            out["isolation"][fam] = {k: (h_ / n_ if n_ else float("nan"), n_) for k, (h_, n_) in iso[fam].items()}
        res["sets"][set_name] = out
    log(f"  fold {test}: A {res['sets']['A']['overall']}  B {res['sets']['B']['overall']} ({time.time() - t0:.0f} s)")
    return res


def summarize(results):
    subs = [r["subject"] for r in results]
    L = [f"X4 PAMAP2, LOSO subjects {subs}, seed {SEED}; supervised fault model trained on set A = {SET_A} "
         f"injected into the validation subject; test: {N_SCHED} set-A and {N_SCHED} set-B schedules per subject.",
         "Attribution AUROC at the window-sensor level (mean over subjects); per family: that family's windows vs "
         "all clean window-sensors.", ""]
    methods = list(results[0]["sets"]["A"]["overall"].keys())
    for st in ("A", "B"):
        L.append(f"Set {st} overall: " + "  ".join(
            f"{m} {np.nanmean([r['sets'][st]['overall'][m] for r in results]):.3f}" for m in methods))
    L.append("")
    sup, lf, rc = methods
    for st in ("A", "B"):
        d1 = np.array([r["sets"][st]["overall"][lf] - r["sets"][st]["overall"][sup] for r in results])
        d2 = np.array([r["sets"][st]["overall"][lf] - r["sets"][st]["overall"][rc] for r in results])
        rng = np.random.default_rng(0)
        ci = lambda d: np.quantile(d[rng.integers(0, len(d), (10000, len(d)))].mean(1), [0.025, 0.975])  # noqa: E731
        L.append(f"Set {st}: label-free - supervised {d1.mean():+.3f} CI {np.round(ci(d1), 3).tolist()};  "
                 f"label-free - Recon-FD {d2.mean():+.3f} CI {np.round(ci(d2), 3).tolist()}  (subject bootstrap)")
    L.append("")
    for st, fams in (("A", SET_A), ("B", SET_B)):
        L.append(f"Per family, set {st} (AUROC: supervised / label-free / Recon-FD; isolation of label-free "
                 f"ERASE among alarmed episodes, n):")
        for fam in fams:
            a = [np.nanmean([r["sets"][st]["per_family"][fam][m] for r in results]) for m in methods]
            hn = [r["sets"][st]["isolation"][fam]["ERASE v3 (critic)"] for r in results]
            hits = sum(v[0] * v[1] for v in hn if v[1])
            n = sum(v[1] for v in hn)
            L.append(f"    {fam:<12} {a[0]:.3f} / {a[1]:.3f} / {a[2]:.3f}   isolation {hits / n if n else float('nan'):.2f} (n={n})")
    coef = np.array([r["coef"] for r in results]).mean(0)
    L.append("")
    L.append("supervised model coefficients (standardised; Gamma, crit_min, recon, z, flag, logSD, logMAD): "
             + str(np.round(coef, 2).tolist()))
    return "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x04_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    splits = load_json(x3.PROC / "splits.json")
    raw = x3.load_streams(splits["all_ids"])
    results = []
    for fd in splits["folds"]:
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
