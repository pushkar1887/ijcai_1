"""Stage K self-check: recompute the pooled false-blame curves, the nine matched thresholds, the per-unit isolated
detection, the primary differences and the sign-flip p-values from caf/results/kill/{pamap2,tep}/*.npz,
independently of kill_test.summarize; check the design (counts, held-out sets, identical fault schedules across
seeds and methods) and the summary file.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_kill.py"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
R = Path(r"D:\ijcai\caf\results\kill")
SJ = json.loads((R / "summary.json").read_text(encoding="utf-8"))
fails = 0
FOLDS = {"A": (0, 3, 5, 9), "B": (1, 4, 7, 10), "C": (2, 6, 8, 11)}     # activity indices 0..11 (ACT_IDS order)


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


def load(ds):
    out = []
    for p in sorted((R / ds).glob("*.npz")):
        z = np.load(p, allow_pickle=False)
        d = {k: z[k] for k in z.files}
        d["meta"] = json.loads(str(z["meta"]))
        d["name"] = p.stem
        out.append(d)
    return out


def h_star(fb, f):
    """Own implementation: scan from the largest h downwards while FB stays <= f."""
    i = len(fb)
    while i > 0 and fb[i - 1] <= f:
        i -= 1
    return (i, True) if i < len(fb) else (len(fb) - 1, False)


def signflip_exact(d):
    obs = np.mean(d)
    cnt = sum(np.mean(np.array(s) * d) >= obs - 1e-12 for s in itertools.product((-1, 1), repeat=len(d)))
    return cnt / 2 ** len(d)


for ds, step_h, M, b in (("pamap2", 128 / 100 / 3600, 3, 1e-3 / (128 / 100 / 3600)), ("tep", 1 / 5, 6, 1e-3 / (1 / 5))):
    rs = load(ds)
    if not rs:
        check(False, f"{ds}: no result files")
        continue
    methods = [str(x) for x in rs[0]["methods"]]
    hgrid = rs[0]["hgrid"]
    check(all(list(map(str, r["methods"])) == methods for r in rs) and all(np.allclose(r["hgrid"], hgrid) for r in rs),
          f"{ds}: same methods and h grid in all {len(rs)} files")
    if ds == "pamap2":
        keys = {(r["meta"]["subject"], r["meta"]["fold"], r["meta"]["seed"]) for r in rs}
        full = {(s, f, sd) for s in range(101, 109) for f in "ABC" for sd in (0, 1, 2)}
        check(keys == full, f"pamap2: all 72 fits present ({len(keys)})")
        check(all(sorted(r["meta"]["held"]) == sorted(FOLDS[r["meta"]["fold"]]) for r in rs),
              "pamap2: held-out activities match folds A/B/C")
        check(all(r["meta"]["epochs"] == 20 for r in rs), "pamap2: 20 epochs everywhere")
        same = True
        for s, f in itertools.product(range(101, 109), "ABC"):
            fams = [r["fam"].tolist() + r["sensor"].tolist() for r in rs if r["meta"]["subject"] == s and r["meta"]["fold"] == f]
            same &= all(x == fams[0] for x in fams)
        check(same, "pamap2: identical fault schedules across seeds for each subject and fold")
        unit = np.concatenate([np.full(len(r["det"]), r["meta"]["subject"]) for r in rs])
    else:
        check(sorted(r["meta"]["seed"] for r in rs) == [0, 1, 2], "tep: seeds 0, 1, 2 present")
        check(all(r["meta"]["n_test_runs"] == 250 for r in rs), "tep: 250 test runs per seed")
        check(all(r["fam"].tolist() == rs[0]["fam"].tolist() and r["unit"].tolist() == rs[0]["unit"].tolist() for r in rs),
              "tep: identical fault schedules across seeds")
        check(all(len(r["det"]) == 500 for r in rs), "tep: 2 schedules x 250 runs = 500 episodes per seed")
        check(all(r["meta"]["n_train"] == 40 * 121 and r["meta"]["n_cal"] == 10 * 121 for r in rs),
              "tep: trained on 40 fault-free runs (4840 windows), calibrated on 10 (1210)")
        unit = np.concatenate([r["unit"] for r in rs])
    hours_un = sum(int(r["steps_unseen"]) for r in rs) * step_h * M
    FB = sum(r["fb_unseen"].astype(float) for r in rs) / hours_un
    iso = np.concatenate([r["iso"] for r in rs])
    units = sorted(set(unit.tolist()))
    levels = b * 10.0 ** (np.arange(9) / 4.0)
    per = {}
    for k, m in enumerate(methods):
        idx = [h_star(FB[k], f)[0] for f in levels]
        u = np.array([np.mean([iso[unit == x, k, i].mean() for i in idx]) for x in units])
        per[m] = u
        js = SJ[ds]["per"][m]
        check(abs(u.mean() - js["ID"]) < 1e-9, f"{ds} {m}: mean-over-budgets ID {u.mean():.4f} matches summary")
        lv = js["levels"]
        check(all(abs(lv[i]["h"] - hgrid[idx[i]]) < 1e-9 for i in range(9)), f"{ds} {m}: nine h* match")
        check(all(FB[k, idx[i]] <= levels[i] + 1e-12 or not lv[i]["met"] for i in range(9)),
              f"{ds} {m}: FB at each h* within its budget")
    d = per["critic"] - per["reg_hetero"]
    t = SJ["tests"][ds]
    check(abs(d.mean() - t["diff"]) < 1e-9, f"{ds}: primary difference {d.mean():+.4f} matches")
    if ds == "pamap2":
        p = signflip_exact(d)
        check(abs(p - t["p"]) < 1e-12, f"pamap2: exact sign-flip p {p:.4g} matches {t['p']:.4g}")
    else:
        rng = np.random.default_rng(123)
        s = rng.choice([-1.0, 1.0], (20000, len(d)))
        p = (1 + ((s * d).mean(1) >= d.mean() - 1e-12).sum()) / 20001
        check(abs(p - t["p"]) < 0.01 or (p < 0.001 and t["p"] < 0.001), f"tep: Monte Carlo sign-flip p {p:.4g} ~ {t['p']:.4g}")
    check(t["crit_ge_homo"] == bool(per["critic"].mean() >= per["reg_homo"].mean()), f"{ds}: critic >= homo flag matches")

# Holm and the decision rule
tests = SJ["tests"]
order = sorted(tests, key=lambda k: tests[k]["p"])
rej, alive = {}, True
for i, ds in enumerate(order):
    rej[ds] = alive and tests[ds]["p"] <= 0.05 / (len(order) - i)
    alive = rej[ds]
survive = any(rej[ds] and tests[ds]["crit_ge_homo"] for ds in tests)
S = (R / "summary.txt").read_text(encoding="utf-8")
check(("SURVIVES" in S and "DOES NOT SURVIVE" not in S) == survive, f"decision rule in summary.txt matches recomputation ({survive})")
print(f"\n{fails} BAD")
sys.exit(1 if fails else 0)
