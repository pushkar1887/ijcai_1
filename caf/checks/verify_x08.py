"""X8 self-check. (1) Recompute headline numbers from caf/results/x08/results.json independently of the
summary code and compare them with summary.txt; (2) check the numbers quoted in the plan's X8 status block.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x08.py"""
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x08")
res = json.loads((R / "results.json").read_text(encoding="utf-8"))
S = (R / "summary.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


MAIN = "ERASE v3.1 (critic)"
eps = res["episodes"]
n_runs = len(res["runs"])
check(all(len(v) == 2 * n_runs for v in eps.values()), f"every method has 2 episodes per test run ({2 * n_runs})")
check(len(res["faults"]) == 2 * n_runs, "fault log has one entry per faulted copy")
# the same fault drives every method's episode i
for v, ev in eps.items():
    same = all(e["family"] == f["family"] and e["fault"] == f["fault"] and e["group"] == f["group"]
               for e, f in zip(ev, res["faults"]))
    check(same, f"{v}: episode i matches fault log i")
# faults are one transmitter, inside the run, xmeas only
check(all(f["var"].startswith("xmeas") for f in res["faults"]), "every injected fault is on an xmeas transmitter")
check(all(1 <= f["start"] < f["end"] <= 960 and 80 <= f["end"] - f["start"] <= 240 for f in res["faults"]),
      "fault windows inside the run, 4-12 h long")


def iso(ev):
    al = [e for e in ev if e["alarmed"]]
    return sum(e["isolated"] for e in al) / len(al), len(al)


# X8-2 recomputed
bs = [e for e in eps[MAIN] if e["family"] in ("bias", "stuck")]
x82, _ = iso(bs)
check(f"X8-2 ERASE v3.1 isolation on bias + stuck (M = 6): {x82:.3f}" in S, f"X8-2 recomputed {x82:.3f} matches summary")
# ladder at M = 6 is the main evaluation (same seeds, same groups)
l6 = res["ladder"]["6"]
iso_main, n_al = iso(eps[MAIN])
check(abs(l6["isolate"] - iso_main) < 1e-9 and l6["n_alarmed"] == n_al,
      f"ladder M = 6 isolation {l6['isolate']:.4f} equals the main run's {iso_main:.4f} ({n_al} alarmed)")
# X8-3 point estimate recomputed
pr = [i for i, e in enumerate(eps[MAIN]) if e["fault"] > 0]
d = iso([eps[MAIN][i] for i in pr])[0] - iso([eps["PCA SPE+RBC"][i] for i in pr])[0]
check(f"PCA SPE+RBC = {d:+.3f}" in S, f"X8-3 point difference {d:+.3f} matches summary")
# validity: recompute fault-free false alarm table rows
for v, dct in res["false_alarms"].items():
    check(f"{v:<22}{dct['0']:>12.4f}" in S, f"X8-5 {v} fault-free rate {dct['0']:.4f} in summary")
# state: FAR / FDR rows
st = res["state"]
for name in ("HMM fused", MAIN, "PCA T2|SPE"):
    fdr = {int(k): x for k, x in st[name]["fdr"].items()}
    det = np.mean([fdr[f] for f in fdr if f not in (3, 9, 15)])
    check(f"{name:<22}{st[name]['far']:>7.3f}{det:>13.3f}" in S, f"X8-1 {name}: FAR {st[name]['far']:.3f}, FDR {det:.3f}")

SRC = {"S": S, "M2": (R / "m2_check.txt").read_text(encoding="utf-8"),
       "FIT": (R / "fit_stdout_run1.txt").read_text(encoding="utf-8"),
       "EV": (R / "eval2_stdout.txt").read_text(encoding="utf-8")}
CASES = [  # (text in the plan, [(source, text in the source), ...])
    ("HMM fused **0.886**, ERASE v3.1 **0.863**, z 0.849; registered PCA 0.796",
     [("S", "HMM fused               0.013        0.886"), ("S", "ERASE v3.1 (critic)     0.015        0.863"),
      ("S", "ERASE v3 (z)            0.016        0.849"), ("S", "PCA T2|SPE              0.017        0.796")]),
    ("(means + SDs, **0.953**)", [("S", "PCA T2|SPE (mean+SD)    0.019        0.953")]),
    ("Faults 3/9/15: 0.020–0.032", [("S", "0.796       0.020"), ("S", "0.849       0.032")]),
    ("isolation on bias + stuck **1.000** (n = 228), but detection **0.105**",
     [("S", "X8-2 ERASE v3.1 isolation on bias + stuck (M = 6): 1.000 (detect 0.105, n = 228)")]),
    ("ERASE v3.1 - PCA-RBC **+0.625 [+0.531, +0.698]**; vs PCA (means + SDs) +0.598 [+0.510, +0.673]",
     [("S", "PCA SPE+RBC = +0.625  95% CI [+0.531, +0.698]"), ("S", "PCA SPE+RBC (mean+SD) = +0.598  95% CI [+0.510, +0.673]")]),
    ("Per *episode* (post hoc) it reverses: -0.225 [-0.278, -0.172]",
     [("S", "ERASE v3.1 (critic) - PCA SPE+RBC = -0.225  95% CI [-0.278, -0.172]")]),
    ("0.571 / 0.550 in fault-free runs (n = 28) vs 0.423 / 0.464 in process runs (n = 97)",
     [("S", "fault-free runs detect/isolate 0.571/0.550 (n 28); process runs 0.423/0.464 (n 97)")]),
    ("all syndrome methods ≤ 0.0044; known process faults, ERASE v3.1 **0.0001**, while PCA-RBC **0.4426** (89×) and PCA (means + SDs) 0.5348 (107×)",
     [("S", "ERASE v3 (z)                0.0044       0.0070  0.0646 (f7)"), ("S", "ERASE v3.1 (critic)         0.0000       0.0001"),
      ("S", "PCA SPE+RBC                 0.0006       0.4426"), ("S", "PCA SPE+RBC (mean+SD)       0.0022       0.5348")]),
    ("z, Recon-FD and GOS sit at 0.0054–0.0072 on process runs (1.1–1.4×), up to 0.065 on single faults (f7 for z, f6 for Recon-FD/GOS)",
     [("S", "Recon-FD                    0.0001       0.0054  0.0484 (f6)"), ("S", "GOS-ARX                     0.0000       0.0072  0.0392 (f6)")]),
    ("ERASE v3.1 0.0001 → **0.0016** (14×, still 0.3× the bound); Recon-FD 0.0052 → **0.1251** (25× the bound)",
     [("S", "ERASE v3.1 (critic)    main 0.0001   leave-3-out 0.0016"), ("S", "Recon-FD               main 0.0052   leave-3-out 0.1251")]),
    ("GOS fell (0.0058 → 0.0005)", [("S", "GOS-ARX                main 0.0058   leave-3-out 0.0005")]),
    ("**0.691** / 0.987 / 0.988 / 0.982 / 0.973 (M = 2…6)",
     [("S", "M = 2: detect 0.152  isolate 0.691"), ("S", "M = 3: detect 0.153  isolate 0.987"), ("S", "M = 4: detect 0.114  isolate 0.988"),
      ("S", "M = 5: detect 0.088  isolate 0.982"), ("S", "M = 6: detect 0.072  isolate 0.973")]),
    ("ERASE v3.1 0.671 vs HMM fused 0.672, -0.000 [-0.005, +0.005]",
     [("S", "ERASE v3.1 (critic) 0.671 vs HMM fused 0.672; diff -0.000 95% CI [-0.005, +0.005]")]),
    ("| ERASE v3.1 (critic) | 0.080 / 1.000 / 6.6 h | 0.070 / 0.966 / 4.4 h | 0.070 |",
     [("S", "ERASE v3.1 (critic)    0.080 / 1.000 / 6.6 h"), ("S", "ERASE v3.1 (critic)    0.070 / 0.966 / 4.4 h"), ("S", "    ERASE v3.1 (critic)    0.070\n")]),
    ("| ERASE v3 (z) | 0.490 / 0.828 / 3.2 h | 0.380 / 0.830 / 2.9 h | **0.355** |",
     [("S", "ERASE v3 (z)           0.490 / 0.828 / 3.2 h"), ("S", "ERASE v3 (z)           0.380 / 0.830 / 2.9 h"), ("S", "    ERASE v3 (z)           0.355\n")]),
    ("| Recon-FD | 0.180 / 0.394 / 2.3 h | 0.203 / 0.543 / 3.0 h | 0.175 |",
     [("S", "Recon-FD               0.180 / 0.394 / 2.3 h"), ("S", "Recon-FD               0.203 / 0.543 / 3.0 h"), ("S", "    Recon-FD               0.175\n")]),
    ("| GOS-ARX | 0.350 / 0.667 / 4.4 h | 0.295 / 0.530 / 3.9 h | 0.200 |",
     [("S", "GOS-ARX                0.350 / 0.667 / 4.4 h"), ("S", "GOS-ARX                0.295 / 0.530 / 3.9 h"), ("S", "    GOS-ARX                0.200\n")]),
    ("| PCA SPE + RBC (registered) | 0.550 / 0.881 / 1.0 h | 0.490 / 0.340 / 1.0 h | 0.295 |",
     [("S", "PCA SPE+RBC            0.550 / 0.881 / 1.0 h"), ("S", "PCA SPE+RBC            0.490 / 0.340 / 1.0 h"), ("S", "    PCA SPE+RBC            0.295\n")]),
    ("| PCA SPE + RBC, means + SDs (post hoc) | 0.870 / 0.837 / 0.6 h | 0.625 / 0.367 / 0.6 h | **0.360** |",
     [("S", "PCA SPE+RBC (mean+SD)  0.870 / 0.837 / 0.6 h"), ("S", "PCA SPE+RBC (mean+SD)  0.625 / 0.367 / 0.6 h"), ("S", "    PCA SPE+RBC (mean+SD)  0.360\n")]),
    ("z - PCA (means + SDs) **-0.005 [-0.072, +0.068]**; critic - PCA (means + SDs) -0.290 [-0.345, -0.233]",
     [("S", "ERASE v3 (z) - PCA SPE+RBC (mean+SD) = -0.005  95% CI [-0.072, +0.068]"),
      ("S", "ERASE v3.1 (critic) - PCA SPE+RBC (mean+SD) = -0.290  95% CI [-0.345, -0.233]")]),
    ("the critic detects bias 0.13, stuck 0.08, precision 0.05, drift 0.04",
     [("S", "ERASE v3.1 (critic)    bias 0.13/1.00  drift 0.04/0.83  stuck 0.08/1.00  precision 0.05/1.00")]),
    ("larger in 61.6% of the 2,500 pair-episodes (mean +0.107 vs +0.084 log e per step)",
     [("M2", "as TARGET +0.107, as PARTNER +0.084  (n = 2500 pair-episodes)"), ("M2", "target direction is larger: 0.616")]),
    ("highest for bias (0.773, 163/211), a value outside the gauge's normal range, and near chance for drift (0.573) and stuck (0.576)",
     [("M2", "bias 0.773 (163/211)  drift 0.573 (43/75)  stuck 0.576 (53/92)")]),
    ("c* = 1.0 for all five detectors; tempering critic 0.35, recon 0.24, GOS 0.13, z 0.33",
     [("S", "{'ERASE v3.1 (critic)': 1.0, 'ERASE v3 (critic)': 1.0, 'ERASE v3 (z)': 1.0, 'Recon-FD': 1.0, 'GOS-ARX': 1.0}"),
      ("S", "tempering: {'critic': 0.347, 'recon': 0.244, 'gos': 0.13, 'z': 0.328}")]),
    ("PCA k = 20 (means) and 50 (means + SDs)", [("S", "PCA k = 20"), ("EV", "post-hoc PCA (mean+SD): k = 50")]),
    ("main model 571 s, leave-3-out model 431 s, 16.8 min wall in all", [("FIT", "model fitted (571 s)"), ("FIT", "model fitted (431 s)"),
                                                                     ("FIT", "test runs 250 (1005 s)")]),
    ("Evaluation: 92 s from the cached models", [("EV", "done (92 s)")]),
    ("ties the strongest PCA on correct isolations per episode (0.355 vs 0.360)", [("S", "0.355"), ("S", "0.360")]),
    ("with 77× fewer false blames during process faults", [("S", "0.0070"), ("S", "0.5348")]),
]
for p_, srcs in CASES:
    a = p_ in plan
    b = all(t.replace("\\n", "\n") in SRC[k] for k, t in srcs)
    check(a and b, f"plan {a} source {b}: {p_[:70]}")
# recomputed ratios and ranges quoted in the plan
au = res["critic_val_auroc"]
check(f"{min(au):.3f}" == "0.989" and f"{max(au):.3f}" == "0.998", f"critic val AUROC range {min(au):.4f}-{max(au):.4f} = 0.989-0.998")
fa = res["false_alarms"]
kp = lambda v: np.mean([fa[v][str(f)] for f in range(1, 21)])  # noqa: E731
check(round(kp("PCA SPE+RBC") / 0.005) == 89 and round(kp("PCA SPE+RBC (mean+SD)") / 0.005) == 107,
      f"PCA-RBC known-process rates {kp('PCA SPE+RBC') / 0.005:.1f}x and {kp('PCA SPE+RBC (mean+SD)') / 0.005:.1f}x the bound (plan: 89x, 107x)")
check(round(kp("PCA SPE+RBC (mean+SD)") / kp("ERASE v3 (z)")) == 77, f"PCA (mean+SD) / z false blame in process runs {kp('PCA SPE+RBC (mean+SD)') / kp('ERASE v3 (z)'):.1f}x (plan: 77x)")
check(all(1.05 <= kp(v) / 0.005 <= 1.45 for v in ("ERASE v3 (z)", "Recon-FD", "GOS-ARX")), "z, Recon-FD, GOS at 1.1-1.4x the bound in process runs")
u = res["unseen"]
mm = np.mean([fa["ERASE v3.1 (critic)"][str(f)] for f in (1, 12, 14)])
uu = np.mean([u["ERASE v3.1 (critic)"][str(f)] for f in (1, 12, 14)])
check(round(uu / mm) == 14 and round(uu / 0.005, 1) == 0.3, f"leave-3-out ratio {uu / mm:.1f}x, {uu / 0.005:.2f} of the bound")
check(round(np.mean([u["Recon-FD"][str(f)] for f in (1, 12, 14)]) / 0.005) == 25, "Recon-FD leave-3-out 25x the bound")
lad = res["ladder"]
check(f"{lad['3']['isolate'] - lad['2']['isolate']:+.3f}" == "+0.296", "ladder M = 3 step +0.296")
print("\nFAILED:", fails)
