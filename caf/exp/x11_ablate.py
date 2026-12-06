"""X11 PAMAP2 half: ablations (plan §10, X11; lean design registered 2026-12-07 before any run).

Same cached X3 folds, the same 10 fault schedules per subject (rng seeded exactly as X3, seed 0), the same windows.
One part of ERASE v3.1 (critic) is removed or replaced at a time (rows A0-A8 of the plan). Decoders run at c = 1,
as in X3. The cached models are X4's retrain of X3's (X3 itself never cached its fit), so rows that X3 also ran are
NOT expected to reproduce X3's stored numbers; the comparison is printed for information only.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x11_ablate.py [--folds 101,102] [--summary]
Per-fold JSON goes to caf/results/x11/folds/ (resumable).
"""
from __future__ import annotations

import argparse
import json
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
from caf.data.splits import load_json  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402
from caf.models import train as tr  # noqa: E402

OUT = ROOT / "caf" / "results" / "x11"
H, K, M = x3.H, x3.K, x3.M
ROWS = ("A0 full v3.1 (critic)", "A1 no syndrome (flags-only)", "A2 z syndrome only", "A3 no explain-away (v3)",
        "A4 no exogenous flags", "A5 no time decoder", "A6 gated HMM fused", "A8 pairwise Recon-FD")
X3_NAME = {"A1 no syndrome (flags-only)": "Flags-only HMM (per sensor)", "A2 z syndrome only": "ERASE v3 (z)",
           "A3 no explain-away (v3)": "ERASE v3 (critic)", "A6 gated HMM fused": "Gated HMM fused",
           "A0 full v3.1 (critic)": "ERASE v3.1 (critic)"}
FLAT_FAMS = ("stuck", "saturation")         # the families exogenous flat / clip checks exist for


# ------------------------------------------------------------------------------- pairwise Recon-FD (A8)
def fit_pair_recon(fold, streams, train_ids, val_id):
    """One MLP per ordered pair (m -> j): channel j's window features from channel m's alone; trained on clean
    training windows, calibrated on the second half of the clean validation subject (as X3's Recon-FD)."""
    import torch
    from caf.models.nets import ReconMLP
    F = []
    for i in train_ids:
        W, nf, _, _ = runner.stream_windows(streams[i]["X"], streams[i]["y"], x3.WIN, x3.HOP)
        F.append(tr.window_features(W[(nf <= 0.2).all(1)]))
    F = np.concatenate(F)
    mu, sd = F.reshape(-1, F.shape[-1]).mean(0), F.reshape(-1, F.shape[-1]).std(0) + 1e-6
    Ft = torch.tensor((F - mu) / sd, device=tr._dev())
    nets = {}
    for m in range(M):
        for j in range(M):
            if m == j:
                continue
            tr.set_seed(10 * m + j)
            net = ReconMLP(F.shape[-1], 2).to(tr._dev())           # net.nets[1] maps input 0 -> output 1
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
            x = Ft[:, [m, j]]
            for _ in range(40):
                perm = torch.randperm(len(x), device=x.device)
                for b in range(0, len(x), 256):
                    xb = x[perm[b:b + 256]]
                    loss = ((net.nets[1](xb[:, 0]) - xb[:, 1]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            nets[(m, j)] = net.eval()
    pr = dict(nets=nets, mu=mu, sd=sd)
    Wv, nfv, _, _ = runner.stream_windows(streams[val_id]["X"], streams[val_id]["y"], x3.WIN, x3.HOP)
    half = len(Wv) // 2
    ok = (nfv[half:] <= 0.2).all(1)
    pr["cal"] = pair_resid(pr, Wv[half:][ok])
    return pr


def pair_resid(pr, W):
    """(n, M, M): [:, j, m] = squared error of predicting channel j from partner m (NaN diagonal)."""
    import torch
    F = torch.tensor((tr.window_features(W) - pr["mu"]) / pr["sd"], device=tr._dev(), dtype=torch.float32)
    out = np.full((len(W), M, M), np.nan)
    with torch.no_grad():
        for (m, j), net in pr["nets"].items():
            out[:, j, m] = ((net.nets[1](F[:, m]) - F[:, j]) ** 2).mean(-1).cpu().numpy()
    return out


def pair_recon_loge(fold, pr, W, sc):
    """Pairwise log e (n, M, M) [target j, partner m], conformal per column with the target's Mondrian group,
    tempered with Recon-FD's factor, erased targets/partners left out."""
    r = pair_resid(pr, W)
    out = np.full(r.shape, np.nan)
    g, cg = sc["groups"], fold["cal_groups"]
    assert len(cg) == len(pr["cal"]), "pairwise calibration must use X3's calibration windows"
    for j in range(M):
        for m in range(M):
            if m == j:
                continue
            out[:, j, m] = pipe.conformal_loge(r[:, j, m][:, None], pr["cal"][:, j, m][:, None], seed=50 + 3 * j + m,
                                               groups=g[:, j][:, None], cal_groups=cg[:, j][:, None])[:, 0]
    out *= fold["temper"]["recon"][0]
    er = sc["erased"]
    out[er] = np.nan
    out[np.broadcast_to(er[:, None, :], out.shape)] = np.nan
    return out


# ----------------------------------------------------------------------------------------------- decoders
def decoders(fold, sc, crit, prl):
    s, A, nu, fl, er = sc["s"], fold["A"], fold["nu"], sc["flagged"], sc["erased"]
    S = np.prod(s, 1)
    out = {}
    kw = dict(prior=nu, alpha=pipe.ALPHA, beta=pipe.BETA)

    def ev(name, Ause=A, pe=fl, **k):
        o = erase_v3(s[None], Ause, H, pi_exo=pe.astype(float)[None], **kw, **k)
        out[name] = {key: o[key][0] for key in ("belief", "pi", "Gamma", "loge")}
    ev("A0 full v3.1 (critic)", use_z=False, pair_loge=crit[None], explain_away=True)
    f = fl.astype(float)[..., None]
    out["A1 no syndrome (flags-only)"] = {"belief": hmm.forward(np.prod((1 - f) * s + f, 1), A, nu)}
    zc, zg, g = fold["cal_z"], fold["cal_groups"], sc["groups"]
    zfn = lambda le, t: (fold["temper"]["z"][0] * pipe.conformal_loge(                 # noqa: E731
        le, zc, seed=t, groups=g[t][None], cal_groups=zg)) * (~er[t])[None]
    ev("A2 z syndrome only", z_loge_fn=zfn)
    ev("A3 no explain-away (v3)", use_z=False, pair_loge=crit[None])
    ev("A4 no exogenous flags", pe=er, use_z=False, pair_loge=crit[None], explain_away=True)
    ev("A5 no time decoder", Ause=np.full((K, K), 1.0 / K), use_z=False, pair_loge=crit[None], explain_away=True)
    pa = 1 - np.prod(1 - fl.astype(float), 1)
    out["A6 gated HMM fused"] = {"belief": hmm.forward((1 - pa[:, None]) * S + pa[:, None], A, nu)}
    ev("A8 pairwise Recon-FD", use_z=False, pair_loge=prl[None], explain_away=True)
    return out


def per_step_alarms(loge, h_step):
    return loge >= h_step


def matched_h_step(fold, streams, val_id, crit_fn):
    """Per-step threshold whose alarm count on the clean validation subject equals A0's CUSUM alarm count there."""
    X, y = streams[val_id]["X"], streams[val_id]["y"]
    W, nf, _, _ = runner.stream_windows(X, y, x3.WIN, x3.HOP)
    sc = runner.score_windows(fold, W, nf)
    crit = crit_fn(sc)
    o = erase_v3(sc["s"][None], fold["A"], H, prior=fold["nu"], alpha=pipe.ALPHA, beta=pipe.BETA,
                 pi_exo=sc["flagged"].astype(float)[None], use_z=False, pair_loge=crit[None], explain_away=True)
    n_c = int((o["Gamma"][0] >= H).sum())
    le = np.sort(o["loge"][0][~sc["erased"]])[::-1]
    h_step = float(le[n_c]) + 1e-9 if n_c < len(le) else float("inf")       # exactly n_c steps strictly above
    return h_step, n_c, len(W)


def family_acc(lab, belief, faults, starts, T):
    """(correct, n) on labelled windows >= 50% inside a fault, per family (pooled over the stream)."""
    pred = belief.argmax(-1)
    out = {}
    for f in faults:
        mask = np.zeros((T, 1), bool)
        mask[f.start:f.end, 0] = True
        w = pipe.window_mask(mask, starts, x3.WIN)[:, 0] & (lab >= 0)
        c, n = out.get(f.family, (0, 0))
        out[f.family] = (c + int((pred[w] == lab[w]).sum()), n + int(w.sum()))
    return out


def run_fold(raw, fd, log):
    t0 = time.time()
    fold, streams = x4.get_fold(raw, fd, log)
    test, val, train = fd["test"][0], fd["val"][0], fd["train"]
    pr = fit_pair_recon(fold, streams, train, val)
    crit_fn = lambda sc: runner.detector_loge(fold, sc)[0]                     # noqa: E731
    h_step, n_c, n_val = matched_h_step(fold, streams, val, crit_fn)
    log(f"  fold {test}: pairwise Recon-FD fitted; per-step threshold {h_step:.3f} matched to {n_c} CUSUM alarms "
        f"on {n_val} clean validation windows ({time.time() - t0:.0f} s)")
    X, y = streams[test]["X"], streams[test]["y"]
    rng = np.random.default_rng(1000 * 0 + test)                                 # exactly X3's seed-0 stream
    ch = pipe.sample_changes(y)
    res = {"subject": test, "h_step": h_step, "val_cusum_alarms": n_c, "val_windows": n_val, "streams": {}}
    for k in range(-1, x3.N_SCHED):
        faults = [] if k < 0 else pipe.schedule_faults(len(X), M, x3.FS, x3.FAMILIES, rng, ch, x3.C)
        Xf, mask = pipe.inject.inject(X, faults) if faults else (X, np.zeros(X.shape[:2], bool))
        W, nf, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
        fw = pipe.window_mask(mask, starts, x3.WIN)
        sc = runner.score_windows(fold, W, nf)
        crit, rec = runner.detector_loge(fold, sc)
        prl = pair_recon_loge(fold, pr, W, sc)
        outs = decoders(fold, sc, crit, prl)
        r = {}
        for name, o in outs.items():
            r[name] = pipe.eval_beliefs(lab, o["belief"], fw, K)
            if "pi" in o:
                r[name].update(pipe.eval_alarms(o, fw, H, erased=sc["erased"]) if fw.any()
                               else {"alarm_events": int((o["Gamma"] >= H).sum())})
            if faults:
                r[name]["family_acc"] = family_acc(lab, o["belief"], faults, starts, len(X))
        a0 = outs["A0 full v3.1 (critic)"]
        ps = dict(name="A7 per-step test", alarm_events=int(per_step_alarms(a0["loge"], h_step).sum()))
        if fw.any():
            ps.update({key: v for key, v in pipe.eval_alarms(
                dict(pi=a0["pi"], Gamma=np.where(per_step_alarms(a0["loge"], h_step), H, 0.0)), fw, H,
                erased=sc["erased"]).items() if key != "attr_AUROC"})
        r["A7 per-step test"] = ps
        res["streams"]["clean" if k < 0 else f"sched{k}"] = r
    log(f"  fold {test} done ({time.time() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------------ summary
def sub_mean(results, row, key):
    """subject -> mean over the 10 faulted schedules of one metric (X3's subject_table convention)."""
    return {r["subject"]: float(np.nanmean([st[row][key] for k, st in r["streams"].items()
                                            if k != "clean" and key in st[row]])) for r in results}


def boot(d, B=10000, seed=0):
    d = np.asarray(d, float)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def fam_acc_sub(results, row, fams):
    out = {}
    for r in results:
        c = n = 0
        for k, st in r["streams"].items():
            if k == "clean":
                continue
            for f, (ci, ni) in st[row]["family_acc"].items():
                if f in fams:
                    c, n = c + ci, n + ni
        out[r["subject"]] = c / n if n else float("nan")
    return out


def summarize(results, x3_results):
    L = []
    subs = sorted(r["subject"] for r in results)
    L.append(f"X11 PAMAP2 ablations: LOSO {subs}; cached X3 folds; X3's 10 fault schedules per subject (seed 0); c = 1, "
             "h = log 1000 (as X3). Differences are row - A0 (negative = removing the part hurts), subject bootstrap.")
    cells = ("clean-stable acc", "corrupted-stable acc", "clean-changing acc", "corrupted-changing acc", "attr_AUROC",
             "detect", "isolate")
    L.append(f"{'row':<30}" + "".join(f"{c.replace(' acc', ''):>20}" for c in cells))
    tab = {}
    for row in ROWS:
        tab[row] = {c: sub_mean(results, row, c) for c in cells}
        L.append(f"{row:<30}" + "".join(f"{np.nanmean(list(tab[row][c].values())):>20.3f}" for c in cells))
    clean_al = {row: sum(r["streams"]["clean"][row].get("alarm_events", 0) for r in results) for row in ROWS}
    n_clean = sum(r["streams"]["clean"]["A0 full v3.1 (critic)"]["all n"] for r in results)
    L.append("clean-stream alarm events (all subjects; " + f"{n_clean} labelled windows x {M} IMUs): " +
             ", ".join(f"{row.split()[0]} {clean_al[row]}" for row in ROWS if row not in ("A1 no syndrome (flags-only)", "A6 gated HMM fused")))
    L.append("")
    L.append("X11-1 primary metric per row (row - A0) [95% CI]; a part earns its place if the CI is below 0")
    prim = {"A1 no syndrome (flags-only)": "corrupted-changing acc", "A2 z syndrome only": "corrupted-changing acc",
            "A3 no explain-away (v3)": "corrupted-changing acc", "A5 no time decoder": "clean-changing acc",
            "A6 gated HMM fused": "corrupted-changing acc", "A8 pairwise Recon-FD": "corrupted-changing acc"}
    a0 = tab["A0 full v3.1 (critic)"]
    for row, c in prim.items():
        d = [tab[row][c][s] - a0[c][s] for s in subs]
        m, lo, hi = boot(d)
        L.append(f"    {row:<30} {c:<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'earns' if hi < 0 else 'does not earn'}")
    for row, c in (("A5 no time decoder", "corrupted-stable acc"), ("A8 pairwise Recon-FD", "attr_AUROC")):
        d = [tab[row][c][s] - a0[c][s] for s in subs]
        m, lo, hi = boot(d)
        L.append(f"    {row:<30} {c:<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (secondary)")
    fa0 = fam_acc_sub(results, "A0 full v3.1 (critic)", FLAT_FAMS)
    fa4 = fam_acc_sub(results, "A4 no exogenous flags", FLAT_FAMS)
    m, lo, hi = boot([fa4[s] - fa0[s] for s in subs])
    L.append(f"    {'A4 no exogenous flags':<30} {'acc in stuck+saturation':<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
             f"{'earns' if hi < 0 else 'does not earn'}")
    fm0 = fam_acc_sub(results, "A0 full v3.1 (critic)", ("mimic",))
    fm4 = fam_acc_sub(results, "A4 no exogenous flags", ("mimic",))
    m, lo, hi = boot([fm4[s] - fm0[s] for s in subs])
    L.append(f"    {'A4 no exogenous flags':<30} {'acc in mimic (control)':<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  (expected ~0)")
    # A7: per-step test vs CUSUM at matched clean alarm count on the validation subject
    det = {row: sub_mean(results, row, "detect") for row in ("A0 full v3.1 (critic)", "A7 per-step test")}
    dly = {row: sub_mean(results, row, "delay_median") for row in ("A0 full v3.1 (critic)", "A7 per-step test")}
    m, lo, hi = boot([det["A7 per-step test"][s] - det["A0 full v3.1 (critic)"][s] for s in subs])
    ps_clean = sum(r["streams"]["clean"]["A7 per-step test"]["alarm_events"] for r in results)
    L.append(f"    {'A7 per-step test':<30} {'detection rate':<24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  "
             f"{'earns' if hi < 0 else 'does not earn'} (CUSUM {np.mean(list(det['A0 full v3.1 (critic)'].values())):.3f} vs "
             f"per-step {np.mean(list(det['A7 per-step test'].values())):.3f}; median delay {np.nanmean(list(dly['A0 full v3.1 (critic)'].values())):.1f} vs "
             f"{np.nanmean(list(dly['A7 per-step test'].values())):.1f} windows; clean test alarms CUSUM {clean_al['A0 full v3.1 (critic)']} vs per-step {ps_clean})")
    L.append("    matched per-step thresholds: " + ", ".join(f"{r['subject']}: {r['h_step']:.2f} ({r['val_cusum_alarms']} alarms)" for r in sorted(results, key=lambda r: r["subject"])))
    # regression: rows that X3 also ran must reproduce X3
    if x3_results:
        L.append("")
        worst = 0.0
        for row, name in X3_NAME.items():
            for r3 in x3_results:
                r = next((x for x in results if x["subject"] == r3["subject"]), None)
                if r is None or name not in r3["streams"]["sched0"]:
                    continue
                for k in r["streams"]:
                    if k == "clean":
                        continue
                    for c in ("corrupted-changing acc", "clean-stable acc"):
                        a, b = r["streams"][k][row][c], r3["streams"][k][name][c]
                        if not (np.isnan(a) and np.isnan(b)):
                            worst = max(worst, abs(a - b))
        L.append(f"for information: X3 fold JSONs come from X3's own fit (never cached); these models are X4's retrain (cached 2026-11-29 18:20), "
                 f"so rows X3 also ran differ: max |difference| in per-schedule cell accuracy = {worst:.3f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "folds").mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x11_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        splits = load_json(x3.PROC / "splits.json")
        raw = x3.load_streams(splits["all_ids"])
        want = [int(x) for x in args.folds.split(",") if x] or None
        for fd in splits["folds"]:
            s = fd["test"][0]
            path = OUT / "folds" / f"fold{s}.json"
            if (want and s not in want) or path.exists():
                continue
            log(f"fold test={s} val={fd['val'][0]}")
            res = run_fold(raw, fd, log)
            path.write_text(json.dumps(res, default=float), encoding="utf-8")
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((OUT / "folds").glob("fold*.json"))]
    x3r = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((x3.OUT / "folds").glob("fold*_seed0.json"))]
    txt = summarize(results, x3r)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
