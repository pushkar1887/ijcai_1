"""X12-R1 and X14-R1 self-check: recompute the quoted numbers from the result JSONs (independently of the experiment
summaries), check the summaries and the plan's quotes.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x12_r1_x14_r1.py"""
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"D:\ijcai")
plan = (ROOT / "IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def boot(a, b, B=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def fmt(t):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"


# ------------------------------------------------------------------------------------------------ X12-R1
R = json.loads((ROOT / "caf/results/x12/r1/results.json").read_text(encoding="utf-8"))
S12 = (ROOT / "caf/results/x12/r1/summary.txt").read_text(encoding="utf-8")
n, p = 1, 1.0
from scipy.stats import binom  # noqa: E402
while True:                                                       # HB at zero observed risk, eps = delta = 0.1
    p = min(math.exp(-n * math.log(1 / 0.9)), math.e * binom.cdf(0, n, 0.1), 1.0)
    if p <= 0.1:
        break
    n += 1
check(n == 22 and "needs >= 22 calibration units" in S12, f"HB minimum units at zero risk = {n}")
for ds, units, cal in (("PAMAP2", 8, 4), ("TEP", 250, 125), ("Sleep-EDF", 20, 10)):
    d = R[ds]
    check(d["n_units"] == units and d["n_cal"] == cal and len(d["splits"]) == 200, f"{ds}: {units} units, {cal} calibration, 200 splits")
for ds in ("PAMAP2", "Sleep-EDF"):
    check(all(x["tau"] is None for x in R[ds]["splits"]), f"{ds}: abstains in 200/200")
g = [x for x in R["TEP"]["splits"] if x["tau"] is not None]
check(len(g) == 197, f"TEP chooses a tau in 197 splits ({len(g)})")
check(sum(x["unit_risk"] > 0.1 for x in g) == 0 and sum(x["pooled_risk"] > 0.1 for x in g) == 0, "TEP: 0 violations (unit and pooled)")
check(all(abs(x["tau"] - (1 - 1e-6)) < 1e-12 for x in g), "TEP: tau = 1 - 1e-6 in every split")
cov = np.array([x["coverage"] for x in g])
check(f"{np.median(cov):.3f}" == "0.397" and f"{np.quantile(cov, 0.1):.3f}" == "0.363" and f"{np.quantile(cov, 0.9):.3f}" == "0.425",
      "TEP coverage median 0.397 (0.363-0.425)")
ur = np.array([x["unit_risk"] for x in g])
check(f"{np.median(ur):.3f}" == "0.025" and f"{ur.max():.3f}" == "0.048", "TEP unit risk median 0.025, max 0.048")
for txt in ("| TEP | 250 (125) | 3 / 200 | **0 / 200** | 0 / 200 | τ̂ = 1 − 10⁻⁶ in all 197; coverage median **0.397** (10–90%: 0.363–0.425); unit risk median 0.025, max 0.048 | 28 violations, coverage 0.59 |",
            "| PAMAP2 | 8 (4) | **200 / 200** | 0 | 0 | — | 84 violations, coverage 0.83 |",
            "| Sleep-EDF | 20 (10) | **200 / 200** | 0 | 0 | — | 84 violations, coverage 0.82 |"):
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:60]}")
P12 = (ROOT / "caf/results/x12/ltt_diagnostic_posthoc.txt").read_text(encoding="utf-8")
check("TEP        unit splits    violations  28/200" in P12 and "coverage median 0.592" in P12, "X12 extended-grid TEP: 28 violations, coverage 0.59")
check("PAMAP2     unit splits    violations  84/200" in P12 and "coverage median 0.831" in P12, "X12 extended-grid PAMAP2: 84, 0.83")
check("Sleep-EDF  unit splits    violations  84/200" in P12 and "coverage median 0.817" in P12, "X12 extended-grid Sleep-EDF: 84, 0.82")

# ------------------------------------------------------------------------------------------------ X14-R1
D = json.loads((ROOT / "caf/results/x14/r1/results.json").read_text(encoding="utf-8"))
X = {r["subject"]: r for r in json.loads((ROOT / "caf/results/x14/results.json").read_text(encoding="utf-8"))}
PH = json.loads((ROOT / "caf/results/x14/r1/posthoc.json").read_text(encoding="utf-8"))
S14 = (ROOT / "caf/results/x14/r1/summary.txt").read_text(encoding="utf-8")
PT = (ROOT / "caf/results/x14/r1/posthoc_flat_prior.txt").read_text(encoding="utf-8")
PRI, CON = "E6-t + quality + motion Q", "WoLF + motion Q"
col = lambda k, key="mae": np.array([r[key][k] for r in D])  # noqa: E731
check(len(D) == 15 and sum(r["n_onset"] for r in D) == 1829, "15 subjects, 1829 onset windows")
check(all(abs(r["mae"][k] - X[r["subject"]]["mae"][k]) < 1e-6 for r in D for k in ("Kalman", "WoLF (IMQ)", "E6 + quality")),
      "Kalman, WoLF, E6 + quality reproduce X14 per subject")
rows = {"Kalman": ("Kalman", "16.00", "26.54"), "WoLF (IMQ)": ("WoLF (IMQ)", "14.95", "25.59"),
        "E6 + quality": ("E6 + quality (X14)", "17.62", "28.49"), "E6-t + quality": ("**E6-t + quality**", "14.53", "22.48"),
        "E6 x WoLF + quality": ("E6 × WoLF + quality", "**14.01**", "24.11"),
        PRI: ("**E6-t + quality + motion Q (primary)**", "14.56", "**22.40**"), CON: ("WoLF + motion Q (control)", "14.95", "25.59")}
for k, (lab, a, o) in rows.items():
    check(f"{col(k).mean():.2f}" == a.strip("*") and f"{col(k, 'mae_onset').mean():.2f}" == o.strip("*"), f"{k}: {a} / {o}")
    check(f"| {lab} | {a} | {o} |" in plan, f"plan row {k}")
d1 = boot(col(PRI, "mae_onset"), col("WoLF (IMQ)", "mae_onset"))
d2 = boot(col(PRI), col("WoLF (IMQ)"))
check(fmt(d1) == "-3.19 [-6.84, -0.45]" and d1[2] < 0 and fmt(d1) in S14, f"X14R-1 {fmt(d1)} met")
check(fmt(d2) == "-0.40 [-1.48, +0.49]" and d2[0] <= 0 and fmt(d2) in S14, f"X14R-2 {fmt(d2)} met")
s5 = [r for r in D if r["subject"] == 5][0]
check(f"{s5['mae']['E6-t + quality']:.1f}" == "31.3" and f"{s5['raw_mae']:.1f}" == "40.6" and f"{X[5]['mae']['E6 + quality']:.1f}" == "62.5",
      "subject 5: E6-t 31.3, raw 40.6, X14 E6 62.5")
for a, b, want in ((PRI, CON, "-3.19 [-6.84, -0.45]"), ("E6-t + quality", "WoLF (IMQ)", "-3.11 [-6.79, -0.31]"),
                   ("E6 x WoLF + quality", "WoLF (IMQ)", "-1.48 [-3.30, +0.03]")):
    check(fmt(boot(col(a, "mae_onset"), col(b, "mae_onset"))) == want, f"onsets {a} - {b}: {want}")
check(sum(r["a"][PRI] == 0 for r in D) == 12 and all(r["a"][CON] == 0 for r in D), "a = 0 in 12/15 (primary), 15/15 (control)")
check(sum(abs(r["mae"][PRI] - r["mae"]["E6-t + quality"]) < 1e-9 for r in D) == 12
      and all(abs(r["mae"][CON] - r["mae"]["WoLF (IMQ)"]) < 1e-9 for r in D), "primary = E6-t on 12; control = WoLF on 15")
on = col(PRI, "mae_onset") - col("WoLF (IMQ)", "mae_onset")
check((on < 0).sum() == 11 and f"{np.median(on):.2f}" == "-0.65" and (col(PRI) < col("WoLF (IMQ)")).sum() == 8,
      "onsets better on 11/15, median -0.65; all windows better on 8/15")
sub = {r["subject"]: r for r in D}
check([f"{sub[s]['mae_onset'][k]:.1f}" for s in (5, 11) for k in ("WoLF (IMQ)", PRI)] == ["59.4", "36.8", "52.0", "38.4"],
      "subjects 5 and 11 onsets: 59.4 -> 36.8, 52.0 -> 38.4")
pc = lambda k, key="mae": np.array([r[key][k] for r in PH])  # noqa: E731
check(all(abs(r["mae"]["E6-t + quality"] - sub[r["subject"]]["mae"]["E6-t + quality"]) < 1e-9 for r in PH), "post hoc reproduces E6-t + quality")
check(f"{pc('E6-t flat prior').mean():.2f}" == "15.62" and f"{pc('E6-t flat prior', 'mae_onset').mean():.2f}" == "26.92", "flat prior 15.62 / 26.92")
wo = lambda key: np.array([sub[r["subject"]][key]["WoLF (IMQ)"] for r in PH])  # noqa: E731
for got, want in ((boot(pc("E6-t flat prior"), wo("mae")), "+0.66 [-0.10, +1.28]"),
                  (boot(pc("E6-t flat prior", "mae_onset"), wo("mae_onset")), "+1.33 [-1.87, +5.55]"),
                  (boot(pc("E6-t + quality"), pc("E6-t flat prior")), "-1.09 [-2.16, -0.17]"),
                  (boot(pc("E6-t + quality", "mae_onset"), pc("E6-t flat prior", "mae_onset")), "-4.44 [-9.47, -0.78]")):
    check(fmt(got) == want and fmt(got) in PT, f"post hoc {want}")
for txt in ("Onsets, primary - WoLF: **-3.19 bpm [-6.84, -0.45]**", "All windows, primary - WoLF: -0.40 [-1.48, +0.49]",
            "E6-t + quality 14.53 vs Kalman 16.00; subject 5: 31.3 vs raw 40.6 (X14: 62.5)",
            "E6-t flat prior: MAE all 15.62, onsets 26.92. Against WoLF: all +0.66 [-0.10, +1.28], onsets +1.33 [-1.87, +5.55]",
            "E6-t + quality - E6-t flat prior: **all -1.09 [-2.16, -0.17]; onsets -4.44 [-9.47, -0.78].**",
            "Subject 5's onset MAE goes from 59.4 (WoLF) to 36.8, and subject 11's from 52.0 to 38.4",
            "better at onsets on 11 of 15, with a median difference of only -0.65 bpm. Over all windows it is better on 8 of 15"):
    check(txt in plan, f"plan quotes: {txt[:60]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
