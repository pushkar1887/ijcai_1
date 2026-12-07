"""X10-R1 self-check: recompute predicted and observed slopes, ratios, medians and the Spearman correlation from
caf/results/x10/r1/*.json independently of x10_r1.summarize; check the summary and the plan's quotes.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x10_r1.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x10")
S = (R / "r1" / "summary.txt").read_text(encoding="utf-8")
S1 = (R / "r1" / "summary_run1.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
HS = (math.log(20), math.log(100), math.log(1000), math.log(1e4))
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def slope(eps):
    allh = [e for e in eps if all(d is not None for d in e)]
    if len(allh) < 10:
        return float("nan"), len(allh)
    md = [np.mean([e[i] for e in allh]) for i in range(4)]
    return float(np.polyfit(HS, md, 1)[0]), len(allh)


def pred(lv, length):
    lv = np.asarray(lv, float)
    use = lv[np.isfinite(lv) & (lv >= math.log(1e4) / length)]
    return (float(np.mean(1.0 / use)) if len(use) >= 10 else float("nan")), len(use)


D = {k: json.loads((R / "r1" / f"{k}.json").read_text(encoding="utf-8")) for k in ("pamap2", "tep", "sleep", "cinc")}
names = {"pamap2": "PAMAP2", "tep": "TEP", "sleep": "Sleep-EDF", "cinc": "CinC"}
pts, med = [], {}
for k, chans in D.items():
    length = 57 if k == "cinc" else 120
    rs = []
    for ch, d in chans.items():
        p, nu = pred(d["L_val_eps"], length)
        o, na = slope(d["episodes"])
        ok = na >= 10 and nu >= 10
        if ok:
            pts.append((p, o))
            rs.append(o / p)
        check(f"{names[k]:<10}{ch:<18}{len(d['L_val_eps']):>8}{nu:>6}{p:>8.2f}{len(d['episodes']):>9}" in S,
              f"{names[k]} {ch}: pred {p:.2f} from {nu} validation episodes")
        if ok:
            check(f"{o:>8.2f}{o / p:>9.2f}" in S, f"   obs {o:.2f}, obs/pred {o / p:.2f}")
    med[k] = float(np.median(rs)) if rs else float("nan")
check(f"{med['pamap2']:.2f}" == "0.98" and f"{med['sleep']:.2f}" == "1.02" and f"{med['cinc']:.2f}" == "1.14" and math.isnan(med["tep"]),
      f"dataset medians {med}")
check(sum(0.8 <= v <= 1.2 for v in med.values() if v == v) == 3, "3 of 4 datasets in band -> X10R-1 met")
rho = spearmanr([p for p, _ in pts], [o for _, o in pts]).correlation
check(len(pts) == 9 and f"{rho:.2f}" == "0.80", f"Spearman {rho:.2f} over {len(pts)} points -> X10R-2 met")
check(all(len(d["L_val_eps"]) == 0 for d in D["tep"].values()), "TEP: no 120-step validation episodes")
old = {k: json.loads((R / f"{k}.json").read_text(encoding="utf-8")) for k in ("pamap2", "tep", "sleep")}
check(all(old[k][c]["episodes"] == D[k][c]["episodes"] for k in old for c in old[k]), "test episodes identical to X10's")
reg = json.loads((R / "r1" / "tep_run1.json").read_text(encoding="utf-8"))
check(all(reg[g]["episodes"] == D["tep"][g]["episodes"] and reg[g]["L"] == D["tep"][g]["L"] for g in reg), "TEP rerun reproduces the registered file")
check(S.splitlines()[:25] == S1.splitlines()[:25], "registered part of the summary unchanged by the post-hoc rerun")
# post hoc TEP
r = []
for g, d in D["tep"].items():
    p, _ = pred(d["L_val_runs"], 120)
    r.append(slope(d["episodes"])[0] / p)
check([f"{x:.2f}" for x in r] == ["0.86", "0.87", "0.85", "1.02", "0.96", "0.83"] and f"{np.median(r):.2f}" == "0.87", f"TEP post hoc {np.median(r):.2f}")
lt = [np.mean(D["cinc"][c]["L_eps"]) for c in ("ECG", "ABP", "PLETH")]
check([f"{x:.3f}" for x in lt] == ["1.372", "0.741", "1.331"], f"CinC test mean L {lt}")
det = [np.mean([e[-1] is not None for e in D["cinc"][c]["episodes"]]) for c in ("ECG", "ABP", "PLETH")]
check([f"{x:.2f}" for x in det] == ["0.75", "0.63", "0.76"], f"CinC detection at log 1e4 {det}")
X10 = (R / "summary.txt").read_text(encoding="utf-8")
check("PAMAP2     median slope x L_hat 1.05" in X10 and "TEP        median slope x L_hat 1.00" in X10
      and "Sleep-EDF  median slope x L_hat 1.43" in X10 and "Spearman(1 / L_hat, slope) = 0.61" in X10, "X10 comparison values")
for txt in ("| X10R-1 | Median obs ÷ pred: PAMAP2 **0.98**, Sleep-EDF **1.02**, CinC **1.14** (in band); TEP undefined (OUT) | **Met** (3 of 4) |",
            "| X10R-2 | Spearman(predicted, observed slope) = **0.80** over 9 points | **Met** (registered ≥ 0.7) |",
            "| PAMAP2 | IMU0 / IMU1 / IMU2 | 156 (133 / 133 / 128) | 2.61 / 1.73 / 2.10 | 156 (144 / 143 / 147) | 1.81 / 1.69 / 2.17 | 0.69 / 0.98 / 1.03 → **0.98** |",
            "| Sleep-EDF | Fpz-Cz / Pz-Oz / EOG | 165 (160 / 157 / 157) | 2.28 / 2.16 / 2.51 | 327 (308 / 309 / 307) | 2.21 / 2.55 / 2.55 | 0.97 / 1.18 / 1.02 → **1.02** |",
            "| CinC | ECG / ABP / PLETH | 738 / 309 / 621 (513 / 165 / 431) | 0.82 / 1.01 / 0.73 | 742 / 313 / 621 (560 / 197 / 469) | 0.87 / 1.14 / 0.90 | 1.06 / 1.14 / 1.23 → **1.14** |",
            "Obs ÷ pred per group: 0.86 / 0.87 / 0.85 / 1.02 / 0.96 / 0.83, **median 0.87**, in band",
            "The test episodes' mean PTT log e is ECG 1.372, ABP 0.741, PLETH 1.331",
            "Detection at h = log 10⁴ is 0.75 / 0.63 / 0.76"):
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:60]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
