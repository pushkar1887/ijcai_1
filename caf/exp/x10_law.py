"""X10: one delay law across four fields (plan §10, X10; lean design registered 2026-12-07 before any run).

Lag mimic: from the onset on, channel m shows its own windows from D steps later (D = 2x the critic's negative gap).
Syndrome: per step, the tempered conformal critic log e (c = 1) of channel m, minimum over partners (X7's
syndrome level, no decoder state), so every episode of a channel is a slice of one copy in which that channel is
shifted throughout. L_hat from the validation recordings only; delays on the test recordings, CUSUM restarted at
each episode onset, h in {log 20, log 100, log 1000, log 1e4}. CinC comes from x1011_cinc.py (GitHub Actions).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x10_law.py [--only pamap2,tep,sleep] [--summary]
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

OUT = ROOT / "caf" / "results" / "x10"
HS = (math.log(20), math.log(100), math.log(1000), math.log(1e4))
EP, MAXEP, MIN_ALLH = 120, 20, 10


def syn_min(crit):
    """(..., M, M) pairwise log e -> (..., M) minimum over partners (NaN where no partner has evidence)."""
    allnan = np.isnan(crit).all(-1)
    return np.where(allnan, np.nan, np.nanmin(np.where(allnan[..., None], 0.0, crit), -1))


def delays(seg):
    x = np.nan_to_num(seg, nan=0.0)
    out = []
    for h in HS:
        G, first = 0.0, None
        for t, v in enumerate(x):
            G = max(0.0, G + v)
            if G >= h:
                first = t + 1
                break
        out.append(first)
    return out


EPL = []                                        # post-hoc diagnostic: mean log e of each test episode (in-sample L)


def cut(le, rng, keep_mean=False):
    """Non-overlapping EP-step episodes at a random phase, up to MAXEP; returns their delay lists. With keep_mean,
    the episode's own mean log e is appended to EPL (post hoc; does not change the delays or the rng stream)."""
    n = len(le)
    k = min(MAXEP, n // EP)
    if k == 0:
        return []
    ph = int(rng.integers(0, n - k * EP + 1))
    if keep_mean:
        EPL.extend(float(np.nanmean(le[ph + i * EP: ph + (i + 1) * EP])) for i in range(k))
    return [delays(le[ph + i * EP: ph + (i + 1) * EP]) for i in range(k)]


def ep_means(le, rng):
    """X10-R1: mean log e of each episode, cut exactly like `cut` (own rng; used on validation recordings)."""
    n = len(le)
    k = min(MAXEP, n // EP)
    if k == 0:
        return []
    ph = int(rng.integers(0, n - k * EP + 1))
    return [float(np.nanmean(le[ph + i * EP: ph + (i + 1) * EP])) for i in range(k)]


def shift(W, m, D, axis=0):
    """Channel m (the axis right after the time axis) shows its own windows from D steps later; the last D steps
    are dropped."""
    a, b = [slice(None)] * W.ndim, [slice(None)] * W.ndim
    a[axis], b[axis] = slice(None, -D), slice(D, None)
    out = W[tuple(a)].copy()
    a[axis + 1] = b[axis + 1] = m
    a[axis] = slice(None)
    out[tuple(a)] = W[tuple(b)]
    return out


# --------------------------------------------------------------------------------------------- datasets
def run_pamap2(log):
    import runner
    import x03_pamap2 as x3
    import x04_unseen as x4
    from caf.data.splits import load_json
    splits = load_json(x3.PROC / "splits.json")
    raw = x3.load_streams(splits["all_ids"])
    rec = {"L": {m: [] for m in range(x3.M)}, "eps": {m: [] for m in range(x3.M)}}
    for fd in splits["folds"]:
        fold, streams = x4.get_fold(raw, fd, log)
        D = 2 * fold["min_gap"]
        test, val = fd["test"][0], fd["val"][0]
        rng = np.random.default_rng(10000 + test)
        vrng = np.random.default_rng(20000 + test)                  # X10-R1 (validation episodes)
        for sid, kind in ((val, "L"), (test, "eps")):
            W, nf, _, _ = runner.stream_windows(streams[sid]["X"], streams[sid]["y"], x3.WIN, x3.HOP)
            for m in range(x3.M):
                sc = runner.score_windows(fold, shift(W, m, D), shift(nf, m, D))
                le = syn_min(runner.detector_loge(fold, sc)[0])[:, m]
                if kind == "L":
                    rec["L"][m].append(le[~np.isnan(le)])
                    rec.setdefault("Lval", {}).setdefault(m, []).extend(ep_means(le, vrng))
                else:
                    EPL.clear(); rec["eps"][m] += cut(le, rng, True); rec.setdefault("Lin", {}).setdefault(m, []).extend(EPL)
        log(f"  PAMAP2 fold {test}: D = {D} windows")
    return {f"IMU{m}": dict(L=float(np.concatenate(rec["L"][m]).mean()), n_steps=int(sum(map(len, rec["L"][m]))),
                            episodes=rec["eps"][m], L_test=float(np.mean(rec["Lin"][m])), L_eps=rec["Lin"][m],
                            L_val_eps=rec["Lval"][m]) for m in range(x3.M)}


def run_tep(log):
    import torch
    import x08_tep as x8
    model = torch.load(x8.CACHE / "x08_main.pt", map_location="cuda" if torch.cuda.is_available() else "cpu",
                       weights_only=False)
    model.pop("pca2", None)                                    # not needed here
    X, fault, run, onset = x8.load("train")
    ff = (fault == 0) & (run <= 40)
    mu = X[ff].reshape(-1, X.shape[-1]).mean(0)
    sd = X[ff].reshape(-1, X.shape[-1]).std(0) + 1e-6
    vb = run >= 46
    Wv, _ = x8.windows(x8.to_groups((X[vb] - mu) / sd))
    del X
    Xt, ft, rt, _ = x8.load("test")
    sel = (ft == 0) | ((ft > 0) & (rt <= 10))
    Wt, _ = x8.windows(x8.to_groups((Xt[sel] - mu) / sd))
    del Xt
    D = 2 * x8.MIN_GAP
    rng = np.random.default_rng(10001)
    vrng = np.random.default_rng(20001)                            # X10-R1 (validation episodes)
    out = {}
    for m in range(x8.M):
        EPL.clear()
        res = {}
        for name, W in (("L", Wv), ("eps", Wt)):
            Ws = shift(W, m, D, axis=1)
            sc = x8.score(model, Ws)
            del Ws
            le = syn_min(x8.crit_loge(model, sc))[..., m]               # (N, n)
            res[name] = le
        v = res["L"][~np.isnan(res["L"])]
        out[x8.GROUPS[m]] = dict(L=float(v.mean()), n_steps=int(len(v)),
                                 episodes=[d for row in res["eps"] for d in cut(row, rng, True)], L_test=float(np.mean(EPL)), L_eps=list(EPL),
                                 L_val_eps=[x for row in res["L"] for x in ep_means(row, vrng)],
                                 L_val_runs=[float(np.nanmean(row)) for row in res["L"]])   # X10-R1 post hoc: whole runs
        EPL.clear()
        log(f"  TEP group {x8.GROUPS[m]}: L_hat {v.mean():.3f}")
    return out


def run_sleep(log):
    import torch
    import x09_sleep as x9
    nights = x9.load_nights()
    splits = json.loads((x9.PROC / "splits.json").read_text())
    D = 2 * x9.MIN_GAP
    rec = {"L": {m: [] for m in range(x9.M)}, "eps": {m: [] for m in range(x9.M)}}
    for k, fd in enumerate(splits["folds"]):
        model = torch.load(x9.CACHE / f"x09_f{k}.pt", map_location="cuda" if torch.cuda.is_available() else "cpu",
                           weights_only=False)
        rng = np.random.default_rng(10002 + k)
        vrng = np.random.default_rng(20002 + k)                     # X10-R1 (validation episodes)
        for ids, kind in ((fd["val"][2:], "L"), (fd["test"], "eps")):
            sub = [n for n in nights if n["subject"] in ids]
            for m in range(x9.M):
                Ws = [shift(x9.std_X(n["X"], model["mu"], model["sd"]), m, D) for n in sub]
                lens = [len(w) for w in Ws]
                sc = x9.score(model, np.concatenate(Ws))
                del Ws
                le = syn_min(x9.crit_loge(model, sc))[:, m]
                if kind == "L":
                    rec["L"][m].append(le[~np.isnan(le)])
                    o = 0
                    for n_ in lens:
                        rec.setdefault("Lval", {}).setdefault(m, []).extend(ep_means(le[o:o + n_], vrng))
                        o += n_
                else:
                    o = 0
                    for n_ in lens:
                        EPL.clear(); rec["eps"][m] += cut(le[o:o + n_], rng, True); rec.setdefault("Lin", {}).setdefault(m, []).extend(EPL)
                        o += n_
        log(f"  Sleep-EDF fold {k} done")
        del model
    return {x9.CH[m]: dict(L=float(np.concatenate(rec["L"][m]).mean()), n_steps=int(sum(map(len, rec["L"][m]))),
                           episodes=rec["eps"][m], L_test=float(np.mean(rec["Lin"][m])), L_eps=rec["Lin"][m],
                           L_val_eps=rec["Lval"][m]) for m in range(x9.M)}


# ------------------------------------------------------------------------------------------------ summary
def fit_channel(eps):
    allh = [e for e in eps if all(d is not None for d in e)]
    if len(allh) < MIN_ALLH:
        return float("nan"), float("nan"), len(allh)
    md = [np.mean([e[i] for e in allh]) for i in range(len(HS))]
    slope, C = np.polyfit(HS, md, 1)
    return float(slope), float(C), len(allh)


def summarize(data, cinc_pts):
    from scipy.stats import spearmanr
    L = ["X10 delay law: lag mimic (own signal from 2x the critic gap later); per-step syndrome = min over partners "
         "(critic: tempered conformal, c = 1; CinC: exact PTT); L_hat from validation recordings only; delays on test "
         f"recordings, {EP}-step episodes, CUSUM from onset; h = log 20 / 100 / 1000 / 1e4.", ""]
    L.append(f"{'dataset':<10}{'channel':<18}{'L_hat':>8}{'episodes':>10}" + "".join(f"{'det h=' + str(round(h, 1)):>11}" for h in HS)
             + f"{'n all-h':>9}{'slope':>8}{'slope*L':>9}{'C':>8}")
    pts = []
    for ds, chans in data.items():
        for ch, d in chans.items():
            slope, C, n_allh = fit_channel(d["episodes"])
            det = [np.mean([e[i] is not None for e in d["episodes"]]) if d["episodes"] else float("nan") for i in range(len(HS))]
            pts.append(dict(dataset=ds, channel=ch, L=d["L"], slope=slope, C=C, n_allh=n_allh, n=len(d["episodes"])))
            L.append(f"{ds:<10}{ch:<18}{d['L']:>8.3f}{len(d['episodes']):>10}" + "".join(f"{x:>11.2f}" for x in det)
                     + f"{n_allh:>9}{slope:>8.2f}{slope * d['L']:>9.2f}{C:>8.1f}")
    for p in cinc_pts:
        pts.append(p)
        L.append(f"{'CinC':<10}{p['channel']:<18}{p['L']:>8.3f}{p['n']:>10}{'(see cinc/summary.txt)':>44}"
                 f"{p['n_allh']:>9}{p['slope']:>8.2f}{p['slope'] * p['L']:>9.2f}{p['C']:>8.1f}")
    L.append("")
    L.append("post hoc (not registered): slope x L_test, with L_test = mean log e over the test episodes themselves "
             "(separates the law from the validation-to-test transfer of L_hat)")
    for ds, chans in data.items():
        v = [fit_channel(d["episodes"])[0] * d["L_test"] for d in chans.values() if "L_test" in d]
        lt = [round(d["L_test"], 3) for d in chans.values() if "L_test" in d]
        if v:
            L.append(f"    {ds:<10} L_test {lt}; slope x L_test per channel {[round(x, 2) for x in v]}; median {np.median(v):.2f}")
        jr = []
        for d in chans.values():
            if "L_eps" not in d:
                continue
            sl = fit_channel(d["episodes"])[0]
            inv = [1.0 / l for e, l in zip(d["episodes"], d["L_eps"]) if all(x is not None for x in e) and l > 0]
            jr.append(sl / np.mean(inv) if inv else float("nan"))
        if jr:
            L.append(f"    {ds:<10} slope / mean(1 / L_episode) per channel {[round(float(x), 2) for x in jr]}; median {np.nanmedian(jr):.2f} "
                     "(Jensen check: = 1 if the law holds episode by episode)")
    L.append("")
    passes, rows = 0, []
    for ds in dict.fromkeys(p["dataset"] for p in pts):
        v = [p["slope"] * p["L"] for p in pts if p["dataset"] == ds and p["n_allh"] >= MIN_ALLH]
        med = float(np.median(v)) if v else float("nan")
        ok = 0.8 <= med <= 1.2
        passes += ok
        Cs = [p["C"] for p in pts if p["dataset"] == ds and p["n_allh"] >= MIN_ALLH]
        rows.append(f"    {ds:<10} median slope x L_hat {med:.2f} over {len(v)} channels "
                    f"{'IN' if ok else 'OUT of'} [0.8, 1.2]; median C {np.median(Cs) if Cs else float('nan'):.1f} steps")
    L.append(f"X10-1 delay law: {passes} of {len(rows)} datasets in band (registered: >= 3 of 4)")
    L += rows
    good = [p for p in pts if p["n_allh"] >= MIN_ALLH and p["L"] > 0]
    if len(good) >= 3:
        rho = spearmanr([1 / p["L"] for p in good], [p["slope"] for p in good]).correlation
        L.append(f"X10-2 ranking: Spearman(1 / L_hat, slope) = {rho:.2f} over {len(good)} (dataset, channel) points (registered >= 0.7)")
    return "\n".join(L), pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="pamap2,tep,sleep")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x10_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    fns = {"pamap2": ("PAMAP2", run_pamap2), "tep": ("TEP", run_tep), "sleep": ("Sleep-EDF", run_sleep)}
    if not args.summary:
        for key in args.only.split(","):
            name, fn = fns[key]
            t0 = time.time()
            log(f"{name} start")
            (OUT / f"{key}.json").write_text(json.dumps(fn(log), default=float), encoding="utf-8")
            log(f"{name} done ({time.time() - t0:.0f} s)")
    data = {fns[k][0]: json.loads((OUT / f"{k}.json").read_text(encoding="utf-8"))
            for k in fns if (OUT / f"{k}.json").exists()}
    cp = OUT / "cinc" / "points.json"
    txt, pts = summarize(data, json.loads(cp.read_text()) if cp.exists() else [])
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    (OUT / "points_all.json").write_text(json.dumps(pts), encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
