"""X14 self-check: recompute every number in the plan's X14 status block from caf/results/x14/results.json, independently
of x14_dalia.summarize; check summary.txt and the plan's quotes.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x14.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x14")
S = (R / "summary.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
D = json.loads((R / "results.json").read_text(encoding="utf-8"))
src = (R / "SOURCE.txt").read_text(encoding="utf-8")
DEC = ("Raw", "Kalman", "WoLF (IMQ)", "E6 flat prior", "E6 + quality", "Quality only")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def boot(a, b, B=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def col(k, key="mae"):
    return np.array([r[key][k] for r in D])


check(len(D) == 15 and sorted(r["subject"] for r in D) == list(range(1, 16)), "15 subjects, ids 1-15")
check(sum(r["n_onset"] for r in D) == 1829, f"1829 onset windows ({sum(r['n_onset'] for r in D)})")
check("47766800072" in src and "8c8b24c" in src, "SOURCE.txt names the run and commit")
for k in DEC:
    a, o = col(k).mean(), col(k, "mae_onset").mean()
    check(f"{k:<16}{a:>10.2f}{o:>12.2f}" in S, f"summary row {k}: {a:.2f} / {o:.2f}")
    label = {"Raw": "Raw (spectral peak)", "WoLF (IMQ)": "**WoLF (IMQ)**", "E6 flat prior": "E6, flat prior",
             "E6 + quality": "E6 + quality (ours)", "Quality only": "Quality only (R / π)"}.get(k, k)
    av = f"**{a:.2f}**" if k == "WoLF (IMQ)" else f"{a:.2f}"
    ov = f"**{o:.2f}**" if k == "Quality only" else f"{o:.2f}"
    check(f"| {label} | {av} | {ov} |" in plan, f"plan table row {k}")
e, w = col("E6 + quality"), col("WoLF (IMQ)")
d1 = boot(col("E6 + quality", "mae_onset"), col("WoLF (IMQ)", "mae_onset"))
check(f"{d1[0]:+.2f} bpm [{d1[1]:+.2f}, {d1[2]:+.2f}]" in S and d1[2] >= 0, f"X14-1 {d1[0]:+.2f} [{d1[1]:+.2f}, {d1[2]:+.2f}] not met")
check((col("E6 + quality", "mae_onset") < col("WoLF (IMQ)", "mae_onset")).sum() == 7, "onsets: E6 + quality better on 7 of 15")
for ref, want in (("Kalman", "+1.62 [-0.64, +4.99]"), ("WoLF (IMQ)", "+2.66 [+0.47, +6.16]"), ("E6 flat prior", "-0.32 [-1.17, +0.47]")):
    dd = boot(e, col(ref))
    got = f"{dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]"
    check(got == want and f"E6 + quality - {ref}: {got}" in S, f"all windows vs {ref}: {got}")
check(e.mean() > min(col("Kalman").mean(), w.mean()), "X14-2 not met")
check((e > col("Raw")).sum() == 5, "E6 + quality worse than raw on 5 of 15")
a2 = np.array([r["a2_auroc"] for r in D])
check(f"{np.median(a2):.3f}" == "0.869" and f"{a2.min():.3f}" == "0.809" and f"{a2.max():.3f}" == "0.944", "X14-3 A2 AUROC 0.869 (0.809-0.944)")
check(f"{np.median([r['quality_auroc'] for r in D]):.3f}" == "0.811" and f"{np.mean([r['clean_rate_train'] for r in D]):.3f}" == "0.609",
      "quality AUROC 0.811, clean rate 0.609")
s = {r["subject"]: r for r in D}
check(f"{s[5]['mae']['Raw']:.1f}" == "40.6" and f"{s[5]['mae']['E6 + quality']:.1f}" == "62.5", "subject 5: raw 40.6, E6 + quality 62.5")
check(f"{s[1]['mae_onset']['E6 + quality']:.1f}" == "33.0" and f"{s[1]['mae_onset']['Kalman']:.1f}" == "14.7", "subject 1 onsets: 33.0 vs Kalman 14.7")
check(f"{s[14]['mae']['E6 + quality']:.1f}" == "8.1" and f"{s[14]['mae']['WoLF (IMQ)']:.1f}" == "10.5"
      and min(s[14]["mae"], key=s[14]["mae"].get) == "E6 + quality", "subject 14: E6 + quality best, 8.1 vs WoLF 10.5")
keep = [i for i, r in enumerate(D) if r["subject"] != 5]
check(f"{np.mean((e - w)[keep]):+.2f}" == "+1.07", f"without subject 5, all windows vs WoLF {np.mean((e - w)[keep]):+.2f}")
# gate table at the median Q and R, using the decoder's own formulas (x14_dalia.kalman)
Q, Rm, pr = np.median([r["Q"] for r in D]), np.median([r["R"] for r in D]), np.mean([r["clean_rate_train"] for r in D])
P = Q / 2 + math.sqrt(Q * Q / 4 + Q * Rm)
Sv = P + Rm
check(f"{Q:.2f}" == "2.24" and f"{Rm:.2f}" == "5.47" and f"{math.sqrt(Sv):.1f}" == "3.2", "median Q 2.24, R 5.47, predictive SD 3.2")
rows = []
for r_ in (5, 10, 15):
    fc = math.exp(-r_ * r_ / (2 * Sv)) / math.sqrt(2 * math.pi * Sv)
    p = pr * fc / (pr * fc + (1 - pr) / 160.0)
    k6 = P / (P + Rm / max(p, 1e-3)) * r_
    kw = P / (P + Rm * (1 + r_ * r_ / Sv)) * r_
    rows.append((p, k6, kw))
check([f"{x:.2f}" for x in (rows[0][0], rows[1][0])] == ["0.90", "0.19"] and f"{rows[2][0]:.4f}" == "0.0005", "gate p(clean) 0.90 / 0.19 / 0.0005")
check([f"{x[1]:.2f}" for x in rows[:2]] == ["2.21", "1.44"] and f"{rows[2][1]:.3f}" == "0.013", "E6 moves 2.21 / 1.44 / 0.013")
check([f"{x[2]:.2f}" for x in rows] == ["1.02", "0.75", "0.55"], "WoLF moves 1.02 / 0.75 / 0.55")
check(f"{col('Quality only').mean():.2f}" == "15.15" and f"{col('Quality only', 'mae_onset').mean():.2f}" == "25.55", "quality only 15.15 / 25.55")

CASES = [
    "Onsets, E6 + quality - WoLF: **+2.90 bpm [-1.46, +7.40]** (better on 7 of 15 subjects)",
    "vs Kalman +1.62 [-0.64, +4.99]; vs WoLF **+2.66 [+0.47, +6.16]**; vs E6 flat prior -0.32 [-1.17, +0.47]",
    "median **0.869** (range 0.809–0.944)",
    "| 15 bpm | 0.0005 | **0.013 bpm** | **0.55 bpm** |",
    "Without subject 5, E6 + quality - WoLF on all windows is still +1.07 bpm",
    "Quality-only (R / π) ties WoLF (15.15 vs 14.95; onsets 25.55 vs 25.59)",
    "median AUROC 0.811. The training clean rate is 0.609",
]
for txt in CASES:
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:70]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
