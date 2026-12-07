"""X10-R1 (plan, "X10-R1: per-episode delay law and a cross-record CinC mimic", registered 2026-12-07 before any run).

Critic datasets (PAMAP2, TEP, Sleep-EDF): X10's runners, unchanged except that validation recordings are also cut
into episodes (own rng 20000 + fold) and each episode's mean log e is kept. Test episodes are X10's (checked).
CinC: the role's beat train is replaced by the same role's beats from another record of the same split, at the
same times (rng 30000 + fold); one episode per record (validation: 30-90 s; test: the decision segment).
Predicted slope per channel = mean(1 / L_i) over validation episodes with L_i >= log(1e4) / episode length.
Observed slope = X10's fit over test episodes detected at every h.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x10_r1.py [--only pamap2,tep,sleep,cinc] [--summary]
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

import x10_law as x10  # noqa: E402

OUT = x10.OUT / "r1"
MIN_VAL = 10
NAMES = {"pamap2": "PAMAP2", "tep": "TEP", "sleep": "Sleep-EDF", "cinc": "CinC"}


def run_cinc(log):
    import x06_cinc as x6
    import x1011_cinc as xc
    index = json.loads((x6.PROC / "index.json").read_text())
    splits = json.loads((x6.PROC / "splits.json").read_text())
    W = x6.extract_all(index, log)
    BEATS = x6.extract_beats(index, log)
    rec = {x6.ROLES[m]: dict(L_val_eps=[], episodes=[], L_eps=[]) for m in range(3)}
    for k, fd in enumerate(splits["folds"]):
        model = {"v_ptt": x6.fit_ptt_v(fd["train"], BEATS)}
        rng = np.random.default_rng(30000 + k)
        for role in range(3):
            for ids, seg, kind in ((fd["val"], x6.CAL, "val"), (fd["test"], x6.DEC, "test")):
                pool = [r for r in ids if x6.role_beats(BEATS[r], seg)[role] is not None]
                for r in ids:
                    b = x6.role_beats(BEATS[r], seg)
                    if b[role] is None or sum(x is not None for x in b) < 2 or len(pool) < 2:
                        continue
                    other = pool[int(rng.integers(len(pool)))]
                    while other == r:
                        other = pool[int(rng.integers(len(pool)))]
                    b2 = list(b)
                    b2[role] = x6.role_beats(BEATS[other], seg)[role]
                    le = xc.syndrome(b2, seg, model, W[r]["cal" if kind == "val" else "dec"]["erased"], role)
                    if np.isnan(le).all():
                        continue
                    if kind == "val":
                        rec[x6.ROLES[role]]["L_val_eps"].append(float(np.nanmean(le)))
                    else:
                        rec[x6.ROLES[role]]["episodes"].append(xc.delays(le))
                        rec[x6.ROLES[role]]["L_eps"].append(float(np.nanmean(le)))
        log(f"  CinC fold {k} done")
    return rec


def ep_len(ds):
    return 57 if ds == "CinC" else x10.EP


def summarize(data):
    from scipy.stats import spearmanr
    L = ["X10-R1 per-episode delay law. Predicted slope = mean(1 / L_i) over VALIDATION episodes with L_i >= log(1e4) / length; "
         "observed slope = least-squares slope of the mean delay over TEST episodes detected at every h "
         "(h = log 20 / 100 / 1000 / 1e4). CinC mimic: the role's beats from another record of the same split.", ""]
    L.append(f"{'dataset':<10}{'channel':<18}{'val eps':>8}{'used':>6}{'pred':>8}{'test eps':>9}{'det@1e4':>8}{'n all-h':>8}"
             f"{'obs':>8}{'obs/pred':>9}{'mean L test':>12}")
    pts = []
    for ds, chans in data.items():
        lmin = math.log(1e4) / ep_len(ds)
        for ch, d in chans.items():
            lv = np.array(d["L_val_eps"], float)
            use = lv[np.isfinite(lv) & (lv >= lmin)]
            pred = float(np.mean(1.0 / use)) if len(use) >= MIN_VAL else float("nan")
            slope, C, n_allh = x10.fit_channel(d["episodes"])
            det = float(np.mean([e[-1] is not None for e in d["episodes"]])) if d["episodes"] else float("nan")
            ok = n_allh >= x10.MIN_ALLH and len(use) >= MIN_VAL
            pts.append(dict(dataset=ds, channel=ch, pred=pred, obs=slope, ratio=slope / pred if ok else float("nan"), ok=ok))
            L.append(f"{ds:<10}{ch:<18}{len(lv):>8}{len(use):>6}{pred:>8.2f}{len(d['episodes']):>9}{det:>8.2f}{n_allh:>8}"
                     f"{slope:>8.2f}{(slope / pred if ok else float('nan')):>9.2f}{np.mean(d['L_eps']) if d.get('L_eps') else float('nan'):>12.3f}")
    L.append("")
    passes, rows = 0, []
    for ds in data:
        v = [p["ratio"] for p in pts if p["dataset"] == ds and p["ok"]]
        med = float(np.median(v)) if v else float("nan")
        inb = 0.8 <= med <= 1.2
        passes += inb
        rows.append(f"    {ds:<10} median obs/pred {med:.2f} over {len(v)} channels {'IN' if inb else 'OUT of'} [0.8, 1.2]")
    L.append(f"X10R-1 per-episode delay law: {passes} of {len(rows)} datasets in band (registered: >= 3 of 4) -> "
             f"{'met' if passes >= 3 else 'not met'}")
    L += rows
    good = [p for p in pts if p["ok"]]
    if len(good) >= 3:
        rho = spearmanr([p["pred"] for p in good], [p["obs"] for p in good]).correlation
        L.append(f"X10R-2 ranking: Spearman(pred, obs) = {rho:.2f} over {len(good)} points (registered >= 0.7) -> "
                 f"{'met' if rho >= 0.7 else 'not met'}")
    tep = data.get("TEP", {})
    if tep and all("L_val_runs" in d for d in tep.values()):
        L.append("")
        L.append("Post hoc (not registered): TEP validation runs are 101 steps after the 20-step shift (< 120), so the registered "
                 "prediction is undefined there. Using each validation run as one episode, L_min = log(1e4) / 120:")
        r = []
        for ch, d in tep.items():
            lv = np.array(d["L_val_runs"], float)
            use = lv[np.isfinite(lv) & (lv >= math.log(1e4) / x10.EP)]
            pred = float(np.mean(1.0 / use)) if len(use) >= MIN_VAL else float("nan")
            obs = x10.fit_channel(d["episodes"])[0]
            r.append(obs / pred)
            L.append(f"    TEP {ch:<18} val runs {len(lv)}, used {len(use)}, pred {pred:.2f}, obs {obs:.2f}, obs/pred {obs / pred:.2f}")
        med = float(np.nanmedian(r))
        L.append(f"    TEP median obs/pred {med:.2f} ({'IN' if 0.8 <= med <= 1.2 else 'OUT of'} [0.8, 1.2]; post hoc, not counted)")
    return "\n".join(L), pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="pamap2,tep,sleep,cinc")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x10_r1_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    fns = {"pamap2": x10.run_pamap2, "tep": x10.run_tep, "sleep": x10.run_sleep, "cinc": run_cinc}
    if not args.summary:
        for key in args.only.split(","):
            t0 = time.time()
            log(f"{NAMES[key]} start")
            (OUT / f"{key}.json").write_text(json.dumps(fns[key](log), default=float), encoding="utf-8")
            log(f"{NAMES[key]} done ({time.time() - t0:.0f} s)")
    data = {NAMES[k]: json.loads((OUT / f"{k}.json").read_text(encoding="utf-8")) for k in fns if (OUT / f"{k}.json").exists()}
    chk = []
    for k in ("pamap2", "tep", "sleep"):
        if NAMES[k] in data and (x10.OUT / f"{k}.json").exists():
            old = json.loads((x10.OUT / f"{k}.json").read_text(encoding="utf-8"))
            chk.append(f"{NAMES[k]} {all(old[c]['episodes'] == data[NAMES[k]][c]['episodes'] for c in old)}")
    txt, pts = summarize(data)
    txt += "\ncheck: test episodes identical to X10's: " + ", ".join(chk)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    (OUT / "points.json").write_text(json.dumps(pts), encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
