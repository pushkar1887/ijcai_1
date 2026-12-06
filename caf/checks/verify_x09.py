"""X9 self-check. (1) Recompute headline numbers from caf/results/x09/results.json independently of the
summary code and compare them with summary.txt; (2) check the numbers quoted in the plan's X9 status block.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x09.py"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\x09")
folds = json.loads((R / "results.json").read_text(encoding="utf-8"))
S = (R / "summary.txt").read_text(encoding="utf-8")
plan = Path(r"D:\ijcai\IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
fails = 0
MAIN, Z, RC = "ERASE v3.1 (critic)", "ERASE v3 (z)", "Recon-FD"
M = 3


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def auc(p, n):
    return roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(n))], np.r_[p, n])


# ---- structure: every subject tested exactly once; 39 nights; no test subject in its own fold's training
splits = json.loads(Path(r"D:\ijcai\data\proc\sleepedf\splits.json").read_text())
nights = [n for f in folds for n in f["nights"]]
check(len(folds) == 5 and len(nights) == 39 and len(set(nights)) == 39, f"5 folds, 39 distinct test nights ({len(nights)})")
for f, sp in zip(folds, splits["folds"]):
    subs = {int(n[3:5]) for n in f["nights"]}
    check(subs == set(sp["test"]) and not subs & set(sp["train"] + sp["val"]), f"fold {f['fold']}: test subjects {sorted(subs)} disjoint from train/val")

# ---- X9-1 accuracy recomputed
y = np.concatenate([f["clean"]["y"] for f in folds])
hf = np.concatenate([f["clean"]["hf"] for f in folds])
mn = np.concatenate([f["clean"]["main"] for f in folds])
check(f"HMM fused {(hf == y).mean():.3f}" in S and f"{MAIN} {(mn == y).mean():.3f}" in S,
      f"X9-1 HMM fused {(hf == y).mean():.3f}, ERASE {(mn == y).mean():.3f} match summary")

# ---- X9-5 false alarms recomputed (events per channel-hour at labelled steps)
for v in (MAIN, Z, RC):
    a = sum(f["clean"]["alarms"][v] for f in folds)
    rate = a / (len(y) / 120.0 * M)
    check(f"{v:<22} {rate:.4f}" in S, f"X9-5 {v}: {rate:.4f} per channel-hour ({a} events)")

# ---- negatives and transplant AUROCs recomputed
neg = {v: np.concatenate([np.asarray(f["clean"]["le"][v]).reshape(-1) for f in folds]) for v in (MAIN, Z, RC)}
check(all(len(neg[v]) == len(y) * M for v in neg), "negatives: one log e per labelled channel-step")
ch = np.concatenate([f["transplant"]["channel"] for f in folds])
n_ev = len(ch)
check(n_ev == 20 * 39, f"20 transplant events per night ({n_ev})")
check(all(a != b for f in folds for a, b in zip(f["transplant"]["y"], f["transplant"]["cw_src_y"])),
      "every codeword source has a different stage from its target")
for kind in ("codeword-common", "codeword-local", "movement-common", "movement-local"):
    for v in (MAIN, Z):
        le = np.concatenate([np.asarray(f["transplant"][kind][v]["le"]) for f in folds]).reshape(-1, M)
        p = le.reshape(-1) if kind.endswith("common") else le[np.arange(n_ev), ch]
        a = auc(p, neg[v])
        check(f"{kind:<17}{v:<22} {a:.3f}" in S, f"{kind} {v} AUROC {a:.3f} matches summary")

# ---- X9-2 pooled local AUROC recomputed
for v in (MAIN, Z, RC):
    p = np.concatenate([np.asarray(e["le"]) for f in folds for e in f["local"]["eps"][v]])
    a = auc(p, neg[v])
    check(f"{v:<22} all {a:.3f}" in S, f"X9-2 {v} pooled local AUROC {a:.3f}")
info = [e for f in folds for e in f["local"]["info"]]
check(len(info) == 39 * 3 * 3, f"3 schedules x 3 episodes per night ({len(info)})")
check(all(20 <= e["end"] - e["start"] <= 120 for e in info), "local episodes 20-120 epochs")

# ---- X9-6 case accuracies recomputed
case = [c for f in folds for c in f["case"]]
nl = sum(c["n_lab"] for c in case)
am, ah = sum(c["ok_main"] for c in case) / nl, sum(c["ok_hf"] for c in case) / nl
check(f"{MAIN} {am:.3f}, HMM fused {ah:.3f}" in S, f"X9-6 failure-half accuracy ERASE {am:.3f}, HMM fused {ah:.3f}")

# ---- X9-7 M = 3 isolation recomputed
le = np.concatenate([np.asarray(f["transplant"]["codeword-local"][MAIN]["le"]) for f in folds]).reshape(-1, M)
own = le[np.arange(n_ev), ch]
oth = np.where(np.eye(M, dtype=bool)[ch], -np.inf, le).max(1)
check(f"codeword-local    M = 3: {(own > oth).mean():.3f}" in S, f"X9-7 codeword-local M = 3 isolation {(own > oth).mean():.3f}")

# ---- plan quotes: (text in the plan, [text in summary.txt, ...])
CASES = [
    ("HMM fused **0.836** (macro-F1 0.792), ERASE v3.1 0.842; single channel 0.781–0.805",
     ["HMM fused 0.836 (macro-F1 0.792); ERASE v3.1 (critic) 0.842", "Fpz-Cz 0.805", "EOG 0.781"]),
    ("**0.782 [0.763, 0.802]**: pop 0.796, flatline 0.866, sweat 0.683, EMG 0.788",
     ["all 0.782 [0.763, 0.802]   pop 0.796  flatline 0.866  sweat 0.683  emg 0.788"]),
    ("detect 0.613, isolate 0.947, median delay 7 min", ["detect 0.613, isolate 0.947, per episode 0.607, median delay 7.0 min"]),
    ("Recon-FD 0.860", ["Recon-FD               all 0.860"]),
    ("codeword-common **0.500 [0.485, 0.516]**, codeword-local **0.938 [0.926, 0.950]**",
     ["codeword-common  ERASE v3.1 (critic)    0.500 [0.485, 0.516]", "codeword-local   ERASE v3.1 (critic)    0.938 [0.926, 0.950]"]),
    ("Movement-common **0.373 [0.332, 0.413]**", ["movement-common  ERASE v3.1 (critic)    0.373 [0.332, 0.413]"]),
    ("natural movement in place 0.356", ["ERASE v3.1 (critic) 0.356"]),
    ("Exogenous q on movement **0.769**", ["movement epochs pooled (transplanted + natural, n = 841): 0.769"]),
    ("clean Wake from sleep at 0.763", ["clean Wake vs clean sleep epochs: 0.763"]),
    ("ERASE v3.1 **0.079**, z 0.230, Recon-FD 0.266",
     ["ERASE v3.1 (critic)    0.0794", "ERASE v3 (z)           0.2297", "Recon-FD               0.2657"]),
    ("median 0 but a maximum of 1.57", ["(subjects: median 0.0000, max 1.5723)"]),
    ("ERASE v3.1 − HMM fused **+0.011 [−0.001, +0.025]**; ERASE faulted − clean −0.018",
     ["HMM fused: +0.011 [-0.001, +0.025]", "faulted - clean: -0.018 [-0.026, -0.010]"]),
    ("Alarm on Fpz-Cz in 0.795 of nights (median 13.5 min); first alarm isolated **0.969**; DEFER-SENSOR(Fpz-Cz) on 0.503",
     ["alarm on Fpz-Cz 0.795 of nights, median delay 13.5 min; first alarm isolated to Fpz-Cz 0.969; share of failure steps with DEFER-SENSOR(Fpz-Cz) 0.503"]),
    ("M = 2 **0.486**, M = 3 **0.855**; movement-local 0.526 / 0.869",
     ["codeword-local    M = 3: 0.855   M = 2: 0.486", "movement-local    M = 3: 0.869   M = 2: 0.526"]),
    ("ERASE v3.1 0.776 vs HMM fused 0.641, so **+0.133 [+0.109, +0.158]**",
     ["ERASE v3.1 (critic): 0.776 (clean copy, same epochs: 0.830)", "HMM fused: 0.641", "+0.133 [+0.109, +0.158]"]),
    ("(codeword 0.265, movement 0.288)", ["codeword-common  ERASE v3 (z)           0.265", "movement-common  ERASE v3 (z)           0.288"]),
    ("critic val AUROC 0.89–0.99", ["[0.92, 0.94, 0.886]", "[0.991, 0.985, 0.954]"]),
    ("2,554 s for 5 folds", []),
]
EXTRA = {"2,554 s for 5 folds": "fold 4 done (2554 s)"}
LOG = (R / "x09_stdout.txt").read_text(encoding="utf-8")
for txt, src in EXTRA.items():
    check(src in LOG, f"   run log has: {src}")
for txt, srcs in CASES:
    check(txt.replace("−", "-") in plan, f"plan quotes: {txt[:70]}")
    for s in srcs:
        check(s in S, f"   source has: {s[:70]}")

print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
