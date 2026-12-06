"""X10 + X11, CinC halves (plan §10; lean designs registered 2026-12-07 before any run). CPU only, no torch: runs on
GitHub Actions after the CinC 2015 training set is downloaded from PhysioNet into data/raw/cinc2015.

X10: lag mimic. One role's beat train shows its own beats from 3 s later; the PTT syndrome per 1-s step of that role
     is the minimum over its available partners of the (exact, untempered) PTT pair log e. L_hat from the validation
     records' 30-90 s segments; delays on the test records' decision segment with the CUSUM restarted at its start.
X11: ERASE v3.1 (PTT) with X6's exogenous flags vs without them (pi_exo = erasures only), each with its own c* and tau.

Run from the repo root:  python -I caf/exp/x1011_cinc.py [--folds 0] [--summary]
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

import x06_cinc as x6  # noqa: E402

OUT10, OUT11 = ROOT / "caf" / "results" / "x10" / "cinc", ROOT / "caf" / "results" / "x11" / "cinc"
HS = (math.log(20), math.log(100), math.log(1000), math.log(1e4))
SHIFT = 3.0
V31 = "ERASE v3.1 (PTT)"


def shifted(beats, role):
    b = [None if x is None else x.copy() for x in beats]
    if b[role] is not None:
        x = b[role] - SHIFT                                   # the role shows its own beats from 3 s later
        b[role] = x[x >= 0.0]
    return b


def syndrome(beats, seg, model, erased, role):
    """(T,) per-step log e of `role`: minimum over available partners of the PTT pair log e (NaN: no evidence)."""
    P = x6.ptt_pairs(beats, seg, model, erased)
    v = np.delete(P[:, role, :], role, axis=1)
    out = np.full(len(v), np.nan)
    ok = ~np.isnan(v).all(1)
    out[ok] = np.nanmin(v[ok], 1)
    return out


def delays(le, hs=HS):
    x = np.nan_to_num(le, nan=0.0)
    out = []
    for h in hs:
        G, first = 0.0, None
        for t, v in enumerate(x):
            G = max(0.0, G + v)
            if G >= h:
                first = t + 1
                break
        out.append(first)
    return out


def x10_fold(k, fd, W, BEATS, log):
    model = {"v_ptt": x6.fit_ptt_v(fd["train"], BEATS)}
    res = {"fold": k, "L": {}, "episodes": []}
    for role in range(3):
        vals = []
        for r in fd["val"]:
            b = x6.role_beats(BEATS[r], x6.CAL)
            if b[role] is None or sum(x is not None for x in b) < 2:
                continue
            le = syndrome(shifted(b, role), x6.CAL, model, W[r]["cal"]["erased"], role)
            vals.append(le[~np.isnan(le)])
        v = np.concatenate(vals) if vals else np.empty(0)
        res["L"][x6.ROLES[role]] = dict(L=float(v.mean()) if len(v) else float("nan"), n_steps=int(len(v)))
        for r in fd["test"]:
            b = x6.role_beats(BEATS[r], x6.DEC)
            if b[role] is None or sum(x is not None for x in b) < 2:
                continue
            le = syndrome(shifted(b, role), x6.DEC, model, W[r]["dec"]["erased"], role)
            if np.isnan(le).all():
                continue
            res["episodes"].append(dict(record=r, role=x6.ROLES[role], delays=delays(le), n=int(len(le)),
                                        mean_le=float(np.nanmean(le))))
    log(f"  X10 fold {k}: L_hat " + ", ".join(f"{a} {d['L']:.3f} ({d['n_steps']})" for a, d in res["L"].items()))
    return res


def x11_fold(k, fd, W, meta, BEATS, log):
    t0 = time.time()
    model = x6.fit_model(fd["train"], fd["val"], W, meta, log)
    model["v_ptt"] = x6.fit_ptt_v(fd["train"], BEATS)
    for r in list(fd["val"]) + list(fd["test"]):
        for seg in (x6.CAL, x6.DEC):
            w = W[r]["cal" if seg == x6.CAL else "dec"]
            w["ptt"] = x6.ptt_pairs(x6.role_beats(BEATS[r], seg), seg, model, w["erased"])
    noexo = {r: {s: dict(W[r][s], flagged=W[r][s]["erased"].copy()) for s in ("cal", "dec")}
             for r in list(fd["val"]) + list(fd["test"])}
    res = {"fold": k, "c": {}, "tau": {}, "records": {}}
    for name, WW in (("with exogenous flags", W), ("no exogenous flags", noexo)):
        c = x6.choose_c(model, WW, meta, fd["val"], V31)
        pv = [x6.decode(model, WW[r]["dec"], meta[r][0], V31, c)["belief"][-1, 1] for r in fd["val"]]
        tau = x6.choose_tau(pv, [meta[r][1] for r in fd["val"]])
        res["c"][name], res["tau"][name] = c, tau
        for r in fd["test"]:
            w = WW[r]["dec"]
            o = x6.decode(model, w, meta[r][0], V31, c)
            keep, code, sus = x6.decision(o, w, tau)
            res["records"].setdefault(r, {"type": x6.TYPES[meta[r][0]], "truth": meta[r][1]})[name] = dict(
                p=float(o["belief"][-1, 1]), keep=bool(keep), code=int(code))
    log(f"  X11 fold {k}: c* {res['c']}, tau {({a: round(b, 3) for a, b in res['tau'].items()})} ({time.time() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------------ summary
def summarize10(results):
    L = ["X10 CinC half: lag mimic (role shows its own beats from 3 s later); PTT syndrome, minimum over partners, "
         "exact (untempered), c = 1; L_hat on validation records' 30-90 s; delays on test records' 240-300 s "
         "(CUSUM from the segment start, warm-up from 180 s)."]
    L.append(f"{'role':<8}{'L_hat':>8}{'episodes':>10}" + "".join(f"{'det h=' + str(round(h, 1)):>11}" for h in HS)
             + f"{'n all-h':>9}{'slope':>8}{'slope*L':>9}{'C':>7}")
    pts = []
    for role in x6.ROLES:
        Ls = [r["L"][role]["L"] for r in results if not math.isnan(r["L"][role]["L"])]
        ns = [r["L"][role]["n_steps"] for r in results if not math.isnan(r["L"][role]["L"])]
        Lh = float(np.average(Ls, weights=ns)) if Ls else float("nan")
        eps = [e for r in results for e in r["episodes"] if e["role"] == role]
        det = [np.mean([e["delays"][i] is not None for e in eps]) if eps else float("nan") for i in range(len(HS))]
        allh = [e for e in eps if all(d is not None for d in e["delays"])]
        if len(allh) >= 10:
            md = [np.mean([e["delays"][i] for e in allh]) for i in range(len(HS))]
            slope, C = np.polyfit(HS, md, 1)
        else:
            slope = C = float("nan")
        pts.append(dict(dataset="CinC", channel=role, L=Lh, slope=float(slope), C=float(C), n_allh=len(allh), n=len(eps)))
        L.append(f"{role:<8}{Lh:>8.3f}{len(eps):>10}" + "".join(f"{d:>11.2f}" for d in det)
                 + f"{len(allh):>9}{slope:>8.2f}{slope * Lh:>9.2f}{C:>7.1f}")
    ok = [p["slope"] * p["L"] for p in pts if p["n_allh"] >= 10]
    L.append(f"dataset-level slope x L_hat (median over channels with >= 10 episodes detected at every h): "
             f"{np.median(ok) if ok else float('nan'):.2f} ({len(ok)} channels)")
    return "\n".join(L), pts


def summarize11(results):
    rows = [dict(r, record=k) for res in results for k, r in res["records"].items()]
    L = ["X11 CinC half: ERASE v3.1 (PTT) with vs without X6's exogenous flags; each with its own c* and tau "
         "(TPR >= 0.95 on the validation fold); keep iff P(present) >= tau (X6 decision)."]
    out = {}
    for name in ("with exogenous flags", "no exogenous flags"):
        tpr, tnr, sc, npos, nneg = x6.score(rows, lambda r, n=name: r[n]["keep"])
        out[name] = (tpr, tnr, sc)
        L.append(f"    {name:<22} TPR {tpr:.3f}  TNR {tnr:.3f}  score {sc:.1f}  (n {npos} true / {nneg} false)")
    rng = np.random.default_rng(0)
    d_sc, d_tnr = [], []
    for _ in range(4000):
        b = [rows[i] for i in rng.integers(0, len(rows), len(rows))]
        a1 = x6.score(b, lambda r: r["no exogenous flags"]["keep"])
        a0 = x6.score(b, lambda r: r["with exogenous flags"]["keep"])
        d_sc.append(a1[2] - a0[2])
        d_tnr.append(a1[1] - a0[1])
    dsc = out["no exogenous flags"][2] - out["with exogenous flags"][2]
    dtn = out["no exogenous flags"][1] - out["with exogenous flags"][1]
    L.append(f"    no flags - with flags: score {dsc:+.2f} [{np.quantile(d_sc, 0.025):+.2f}, {np.quantile(d_sc, 0.975):+.2f}], "
             f"TNR {dtn:+.3f} [{np.quantile(d_tnr, 0.025):+.3f}, {np.quantile(d_tnr, 0.975):+.3f}] (record bootstrap); "
             f"{'earns' if np.quantile(d_sc, 0.975) < 0 else 'does not earn'} its place on score")
    L.append(f"    decisions differ on {sum(r['no exogenous flags']['keep'] != r['with exogenous flags']['keep'] for r in rows)} of {len(rows)} records")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    for d in (OUT10, OUT11):
        d.mkdir(parents=True, exist_ok=True)
    logf = open(OUT10.parent / "x1011_cinc_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        index = json.loads((x6.PROC / "index.json").read_text())
        meta = {r["record"]: (x6.TYPES.index(r["alarm"]), int(r["true_alarm"])) for r in index}
        splits = json.loads((x6.PROC / "splits.json").read_text())
        W = x6.extract_all(index, log)
        BEATS = x6.extract_beats(index, log)
        want = [int(x) for x in args.folds.split(",") if x] or None
        for k, fd in enumerate(splits["folds"]):
            if want is not None and k not in want:
                continue
            log(f"fold {k}: train {len(fd['train'])} val {len(fd['val'])} test {len(fd['test'])}")
            (OUT10 / f"fold{k}.json").write_text(json.dumps(x10_fold(k, fd, W, BEATS, log), default=float))
            (OUT11 / f"fold{k}.json").write_text(json.dumps(x11_fold(k, fd, W, meta, BEATS, log), default=float))
    r10 = [json.loads(p.read_text()) for p in sorted(OUT10.glob("fold*.json"))]
    r11 = [json.loads(p.read_text()) for p in sorted(OUT11.glob("fold*.json"))]
    t10, pts = summarize10(r10)
    (OUT10 / "summary.txt").write_text(t10, encoding="utf-8")
    (OUT10 / "points.json").write_text(json.dumps(pts), encoding="utf-8")
    t11 = summarize11(r11)
    (OUT11 / "summary.txt").write_text(t11, encoding="utf-8")
    log(t10 + "\n\n" + t11)


if __name__ == "__main__":
    main()
