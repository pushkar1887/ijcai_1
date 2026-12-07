"""X12: guarantee checks (plan §10, X12; lean design registered 2026-12-07 before any run).

X12-2  Mondrian vs pooled conformal calibration of the learned critic: clean held-out alarm rates, ERASE v3.1 at c = 1,
       on PAMAP2 (8 LOSO folds), TEP (X8 main model) and Sleep-EDF (5 X9 folds).
X12-3  LTT on the EMIT threshold: per-window (unit, max belief, correct) on clean + faulted copies (stored seeds),
       then 200 random unit-level splits (and window-level splits as a diagnostic), eps = delta = 0.10.
X12-1 (consolidation of earlier results) is written into the plan from the earlier result files.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12_guarantees.py [--only pamap2,tep,sleep] [--summary]
"""
from __future__ import annotations

import argparse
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

from caf import pipe  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402
from caf.eval import ltt  # noqa: E402

OUT = ROOT / "caf" / "results" / "x12"
EPS, DELTA, N_SPLIT = 0.10, 0.10, 200


def _dev():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------------------------------- PAMAP2
def pamap2_crit(fold, sc, mondrian):
    import runner
    if mondrian:
        return runner.detector_loge(fold, sc)[0]
    n, M = sc["groups"].shape
    raw, cal = -sc["critic_pair"].reshape(n, -1), fold["cal_critic"]
    crit = np.full(raw.shape, np.nan)
    for col in range(M * M):
        if np.isnan(cal[:, col]).all():
            continue
        ok_c, ok_t = ~np.isnan(cal[:, col]), ~np.isnan(raw[:, col])
        crit[ok_t, col] = pipe.conformal_loge(raw[ok_t, col][:, None], cal[ok_c, col][:, None], seed=1 + col)[:, 0]
    crit = crit.reshape(n, M, M) * fold["temper"]["critic"][0]
    er = sc["erased"]
    crit[er | ((~er).sum(1, keepdims=True) - (~er) < 1)] = np.nan
    return crit


def pamap2_decode(fold, sc, crit):
    o = erase_v3(sc["s"][None], fold["A"], math.log(1000), prior=fold["nu"], alpha=pipe.ALPHA, beta=pipe.BETA,
                 pi_exo=sc["flagged"].astype(float)[None], use_z=False, pair_loge=crit[None], explain_away=True)
    return o["belief"][0], o["Gamma"][0]


def run_pamap2(log):
    import runner
    import x03_pamap2 as x3
    import x04_unseen as x4
    from caf.data.splits import load_json
    splits = load_json(x3.PROC / "splits.json")
    raw = x3.load_streams(splits["all_ids"])
    out = {"mondrian": {}, "ltt": []}
    H = math.log(1000)
    for fd in splits["folds"]:
        fold, streams = x4.get_fold(raw, fd, log)
        test = fd["test"][0]
        X, y = streams[test]["X"], streams[test]["y"]
        rng = np.random.default_rng(1000 * 0 + test)                        # X3's seed-0 stream
        ch = pipe.sample_changes(y)
        for k in range(-1, 3):
            faults = [] if k < 0 else pipe.schedule_faults(len(X), x3.M, x3.FS, x3.FAMILIES, rng, ch, x3.C)
            Xf = pipe.inject.inject(X, faults)[0] if faults else X
            W, nf, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
            sc = runner.score_windows(fold, W, nf)
            belief, G = pamap2_decode(fold, sc, pamap2_crit(fold, sc, True))
            if k < 0:
                hours = len(W) * x3.HOP / x3.FS / 3600.0
                _, Gp = pamap2_decode(fold, sc, pamap2_crit(fold, sc, False))
                out["mondrian"][str(test)] = dict(hours=hours, M=x3.M, mondrian=int((G >= H).sum()), pooled=int((Gp >= H).sum()))
            ok = lab >= 0
            out["ltt"] += [[test, float(b), bool(c)] for b, c in zip(belief.max(-1)[ok], belief.argmax(-1)[ok] == lab[ok])]
        m = out["mondrian"][str(test)]
        log(f"  PAMAP2 fold {test}: clean alarms Mondrian {m['mondrian']} vs pooled {m['pooled']} over {m['hours']:.2f} h x 3 IMUs")
    return out


# ------------------------------------------------------------------------------------------------------ TEP
def tep_crit_pooled(x8, model, sc):
    N, n = sc["s"].shape[:2]
    M = x8.M
    raw = -sc["critic_pair"].reshape(N * n, M, M)
    out = np.full((N * n, M, M), np.nan)
    for a, b in itertools.permutations(range(M), 2):
        out[:, a, b] = pipe.conformal_loge(raw[:, a, b][:, None], model["cal_critic"][:, a, b][:, None], seed=1 + a * M + b)[:, 0]
    return (out * model["temper"]["critic"]).reshape(N, n, M, M)


def run_tep(log):
    import torch
    import x08_tep as x8
    model = torch.load(x8.CACHE / "x08_main.pt", map_location=_dev(), weights_only=False)
    X, fault, run, onset = x8.load("train")
    ff = (fault == 0) & (run <= 40)
    mu, sd = X[ff].reshape(-1, X.shape[-1]).mean(0), X[ff].reshape(-1, X.shape[-1]).std(0) + 1e-6
    del X
    Xt, ft, rt, onset = x8.load("test")
    sel = (ft == 0) | ((ft > 0) & (rt <= 10))
    G, ft, rt = x8.to_groups((Xt[sel] - mu) / sd), ft[sel], rt[sel]
    del Xt
    N, T = G.shape[:2]
    W, starts = x8.windows(G)
    lab = x8.labels(ft, starts, onset)
    hours = W.shape[1] / x8.PER_H
    out = {"mondrian": {}, "ltt": []}
    unit = ft * 100 + rt
    for k in range(-1, 2):
        if k < 0:
            Wk = W
        else:
            Gf = np.empty_like(G)
            for i in range(N):
                Gf[i] = x8.apply_fault(G[i], x8.draw_fault(np.random.default_rng([8000, int(ft[i]), int(rt[i]), k]), T, onset))[0]
            Wk = x8.windows(Gf)[0]
            del Gf
        sc = x8.score(model, Wk)
        o = x8.decode(model, sc, {"critic": x8.crit_loge(model, sc)}, x8.MAIN, model["c"][x8.MAIN])
        if k < 0:
            op = x8.decode(model, sc, {"critic": tep_crit_pooled(x8, model, sc)}, x8.MAIN, model["c"][x8.MAIN])
            for name, sub in (("fault-free", ft == 0), ("process", ft > 0)):
                out["mondrian"][name] = dict(hours=float(sub.sum() * hours), M=x8.M, mondrian=int((o["Gamma"][sub] >= x8.H).sum()),
                                             pooled=int((op["Gamma"][sub] >= x8.H).sum()))
                log(f"  TEP {name}: clean alarms Mondrian {out['mondrian'][name]['mondrian']} vs pooled {out['mondrian'][name]['pooled']}")
        b = o["belief"]
        ok = lab >= 0
        out["ltt"] += [[int(u), float(m), bool(c)] for u, m, c in zip(np.broadcast_to(unit[:, None], ok.shape)[ok], b.max(-1)[ok],
                                                                      (b.argmax(-1) == lab)[ok])]
        del Wk, sc
    return out


# ------------------------------------------------------------------------------------------------ Sleep-EDF
def sleep_crit_pooled(x9, model, sc):
    raw = -sc["critic_pair"]
    out = np.full(raw.shape, np.nan)
    for a, b in itertools.permutations(range(x9.M), 2):
        out[:, a, b] = pipe.conformal_loge(raw[:, a, b][:, None], model["cal_critic"][:, a, b][:, None], seed=1 + a * x9.M + b)[:, 0]
    return out * model["temper"]["critic"]


def run_sleep(log):
    import torch
    import x09_sleep as x9
    nights = x9.load_nights()
    splits = json.loads((x9.PROC / "splits.json").read_text())
    out = {"mondrian": {}, "ltt": []}
    for k, fd in enumerate(splits["folds"]):
        model = torch.load(x9.CACHE / f"x09_f{k}.pt", map_location=_dev(), weights_only=False)
        test = [n for n in nights if n["subject"] in fd["test"]]
        lens = [len(n["y"]) for n in test]
        offs = np.r_[0, np.cumsum(lens)[:-1]].astype(int)
        y = np.concatenate([n["y"] for n in test])
        subj = np.concatenate([np.full(len(n["y"]), n["subject"]) for n in test])
        lab = y >= 0
        W0 = np.concatenate([x9.std_X(n["X"], model["mu"], model["sd"]) for n in test])
        c = model["c"][x9.MAIN]
        for r in range(-1, 3):
            if r < 0:
                W = W0
            else:
                W = W0.copy()
                for i, n in enumerate(test):
                    for ep in x9.draw_local(np.random.default_rng([9000, n["subject"], n["night"], r]), lens[i]):
                        x9.apply_local(W, offs[i], ep)
            sc = x9.score(model, W)
            o = x9.decode(model, sc, {"critic": x9.crit_loge(model, sc)}, lens, x9.MAIN, c)
            if r < 0:
                op = x9.decode(model, sc, {"critic": sleep_crit_pooled(x9, model, sc)}, lens, x9.MAIN, c)
                out["mondrian"][str(k)] = dict(hours=float(lab.sum() / x9.PER_H), M=x9.M,
                                               mondrian=int((o["Gamma"][lab] >= x9.H).sum()), pooled=int((op["Gamma"][lab] >= x9.H).sum()))
            b = o["belief"]
            out["ltt"] += [[int(s), float(m), bool(cc)] for s, m, cc in zip(subj[lab], b.max(-1)[lab], (b.argmax(-1) == y)[lab])]
            if r >= 0:
                del W
        m = out["mondrian"][str(k)]
        log(f"  Sleep-EDF fold {k}: clean alarms Mondrian {m['mondrian']} vs pooled {m['pooled']} over {m['hours']:.1f} h x 3")
        del model, W0
    return out


# ------------------------------------------------------------------------------------------------ summary
BOUNDS = {"PAMAP2": 3600 / 1.28 * math.exp(-math.log(1000)), "TEP": 5 * math.exp(-math.log(1000)),
          "Sleep-EDF": 120 * math.exp(-math.log(1000))}


def ltt_splits(rows, unit_level, seed):
    u = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    c = np.array([r[2] for r in rows], bool)
    rng = np.random.default_rng(seed)
    uu = np.unique(u)
    viol, risks, covs, taus = 0, [], [], []
    for _ in range(N_SPLIT):
        if unit_level:
            cal_u = rng.choice(uu, len(uu) // 2, replace=False)
            cal = np.isin(u, cal_u)
        else:
            cal = rng.random(len(u)) < 0.5
        tau = ltt.ltt_tau(b[cal], c[cal], EPS, DELTA)
        r, cov = ltt.selective(b[~cal], c[~cal], tau)
        viol += r > EPS
        risks.append(r)
        covs.append(cov)
        taus.append(np.nan if tau is None else tau)
    return dict(viol=viol, risk_med=float(np.median(risks)), risk_q90=float(np.quantile(risks, 0.9)),
                cov_med=float(np.median(covs)), tau_med=float(np.nanmedian(taus)), n_abstain=int(np.isnan(taus).sum()),
                n_units=len(uu), n_windows=len(u), base_err=float(1 - c.mean()))


def summarize(data):
    L = [f"X12 guarantee checks. ERASE v3.1 (critic), h = log 1000. LTT: eps = {EPS}, delta = {DELTA}, {N_SPLIT} random splits.", ""]
    L.append("X12-2 clean held-out alarm events per channel-hour, Mondrian vs pooled calibration (c = 1; ratio to the bound in brackets)")
    wins = 0
    for ds, d in data.items():
        m = d["mondrian"]
        hrs = sum(v["hours"] * v["M"] for v in m.values())
        mo, po = sum(v["mondrian"] for v in m.values()) / hrs, sum(v["pooled"] for v in m.values()) / hrs
        wins += po > mo
        bd = BOUNDS[ds]
        L.append(f"    {ds:<10} Mondrian {mo:.4f} ({mo / bd:.1f}x)   pooled {po:.4f} ({po / bd:.1f}x)   bound {bd:.4f}")
        for name, v in m.items():
            h = v["hours"] * v["M"]
            L.append(f"        {name:<12} Mondrian {v['mondrian'] / h:.4f} ({v['mondrian'] / h / bd:.1f}x)  pooled {v['pooled'] / h:.4f} ({v['pooled'] / h / bd:.1f}x)")
    L.append(f"  pooled > Mondrian on {wins} of {len(data)} datasets (registered pass: >= 2 of 3)")
    L.append("")
    L.append(f"X12-3 LTT: violations = splits whose test selective risk > {EPS} (pass: <= {int(DELTA * N_SPLIT)} of {N_SPLIT})")
    for ds, d in data.items():
        for unit_level, name in ((True, "unit splits"), (False, "window splits (diagnostic)")):
            s = ltt_splits(d["ltt"], unit_level, seed=12)
            L.append(f"    {ds:<10} {name:<27} violations {s['viol']:>3}/{N_SPLIT}  test risk median {s['risk_med']:.3f} "
                     f"(90% {s['risk_q90']:.3f})  coverage median {s['cov_med']:.3f}  tau median {s['tau_med']:.2f}  "
                     f"abstain {s['n_abstain']}  [{s['n_units']} units, {s['n_windows']} windows, error at full coverage {s['base_err']:.3f}]")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="pamap2,tep,sleep")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x12_log.txt", "a", encoding="utf-8")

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
            (OUT / f"{key}.json").write_text(json.dumps(fn(log)), encoding="utf-8")
            log(f"{name} done ({time.time() - t0:.0f} s)")
    data = {fns[k][0]: json.loads((OUT / f"{k}.json").read_text(encoding="utf-8")) for k in fns if (OUT / f"{k}.json").exists()}
    txt = summarize(data)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
