"""X4 CinC half self-check: recompute every AUROC, isolation rate and post-hoc number in the plan's X4 CinC status block
from data/proc/x04_cinc/*.npz and caf/results/x04/cinc/fold*.json (independently of x04_cinc.summarize; the bootstrap
CI is checked against summary.txt only); check the plan's quotes.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_x04_cinc.py"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"D:\ijcai")
OUT, SC = ROOT / "caf/results/x04/cinc", ROOT / "data/proc/x04_cinc"
S = (OUT / "summary.txt").read_text(encoding="utf-8")
plan = (ROOT / "IJCAI27_PLAN.md").read_text(encoding="utf-8").replace("\u2212", "-")
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}")
    fails += not ok


res = [json.loads((OUT / f"fold{k}.json").read_text(encoding="utf-8")) for k in range(5)]
rows, y, sup, lf, fl, sid = [], [], [], [], [], []
for r in res:
    z = np.load(SC / f"fold{r['fold']}.npz")
    off = len(rows)
    rows += r["streams"]
    y.append(z["y"]), sup.append(z["sup"]), lf.append(z["lf"]), fl.append(z["flag"]), sid.append(z["sid"] + off)
y, sup, lf, fl, sid = map(np.concatenate, (y, sup, lf, fl, sid))
fam = np.array([s["family"] for s in rows])[sid]
role = np.array([s["role"] for s in rows])[sid]
A, B = ("mimic", "stuck", "spikes"), ("em", "ma", "bw", "lead-off", "saturation", "gain")


def au(m, s):
    return roc_auc_score(y[m], s[m])


check(len({s["record"] for s in rows}) == 750 and len(rows) == 750 * 9, "750 records x 9 streams")
check(len(y) == 864299 and int(y.sum()) == 127094, f"{len(y)} window-roles, {int(y.sum())} faulty")
check([r["c"] for r in res] == [0.35, 0.18, 0.25, 0.5, 0.35], "c* per fold 0.35 / 0.18 / 0.25 / 0.50 / 0.35")
for st, fams, want, d, ci in (("A", A, ("0.796", "0.802", "0.629"), "+0.5", "[+0.1, +0.9]"), ("B", B, ("0.475", "0.592", "0.492"), "+11.7", "[+11.0, +12.3]")):
    m = np.isin(fam, fams)
    got = tuple(f"{au(m, s):.3f}" for s in (sup, lf, fl))
    check(got == want, f"set {st}: {got}")
    check(f"{100 * (au(m, lf) - au(m, sup)):+.1f}" == d and f"label-free - supervised {d} points {ci}" in S, f"set {st}: diff {d} {ci}")
TAB = {"mimic": ("0.732", "0.778", "0.497", "0.22", "0.02"), "stuck": ("0.873", "0.933", "0.893", "0.23", "0.26"),
       "spikes": ("0.775", "0.689", "0.497", "0.08", "0.02"), "em": ("0.552", "0.543", "0.485", "0.03", "0.01"),
       "ma": ("0.495", "0.554", "0.485", "0.03", "0.01"), "bw": ("0.481", "0.515", "0.485", "0.00", "0.01"),
       "lead-off": ("0.138", "0.769", "0.492", "0.05", "0.00"), "saturation": ("0.411", "0.642", "0.498", "0.06", "0.02"),
       "gain": ("0.784", "0.530", "0.503", "0.06", "0.02")}
for f, want in TAB.items():
    m = fam == f
    a = tuple(f"{au(m, s):.3f}" for s in (sup, lf, fl))
    g = [s for s in rows if s["family"] == f]
    iso = tuple(f"{np.mean([s['isolated'] for s in g if s['M'] == M]):.2f}" for M in (3, 2))
    check(a + iso == want, f"{f}: {a} isolation {iso}")
check(max(float(v[3]) for v in TAB.values()) <= 0.26 and max(float(v[4]) for v in TAB.values()) <= 0.26, "isolation <= 0.26 throughout")
for fams, want in ((("em", "ma", "bw", "saturation", "gain"), ("0.545", "0.557")), (("em", "ma", "bw", "gain"), ("0.579", "0.535")),
                   (("em", "ma", "bw"), ("0.509", "0.537"))):
    m = np.isin(fam, fams)
    check((f"{au(m, sup):.3f}", f"{au(m, lf):.3f}") == want, f"post hoc {fams}: {want}")
lo_sup = [au((fam == "lead-off") & (role == r), sup) for r in ("ECG", "ABP", "PLETH")]
lo_lf = [au((fam == "lead-off") & (role == r), lf) for r in ("ECG", "ABP", "PLETH")]
check(f"{min(lo_sup):.2f}" == "0.13" and f"{max(lo_sup):.2f}" == "0.15" and f"{min(lo_lf):.2f}" == "0.75" and f"{max(lo_lf):.2f}" == "0.81",
      f"lead-off by role: sup {np.round(lo_sup, 3)}, lf {np.round(lo_lf, 3)}")
g_sup = [au((fam == "gain") & (role == r), sup) for r in ("ECG", "ABP", "PLETH")]
g_lf = [au((fam == "gain") & (role == r), lf) for r in ("ECG", "ABP", "PLETH")]
check(f"{min(g_sup):.3f}" == "0.776" and f"{max(g_sup):.3f}" == "0.795" and f"{min(g_lf):.3f}" == "0.474" and f"{max(g_lf):.3f}" == "0.565"
      and "(0.776–0.795 vs 0.474–0.565)" in plan,
      f"gain by role: sup {np.round(g_sup, 3)}, lf {np.round(g_lf, 3)}")
for txt in ("| B = never seen | 0.475 | 0.592 | 0.492 | **+11.7 [+11.0, +12.3]** |",
            "| A = mimic, stuck, spikes | 0.796 | 0.802 | 0.629 | +0.5 [+0.1, +0.9] |",
            "| lead-off | B | 0.138 | **0.769** | 0.492 | 0.05 / 0.00 |",
            "| gain | B | **0.784** | 0.530 | 0.503 | 0.06 / 0.02 |",
            "**Set B without lead-off:** supervised 0.545, label-free 0.557, a tie. **Without lead-off and saturation:** 0.579 vs 0.535",
            "**Real ECG noise (NSTDB em/ma/bw):** 0.509 vs 0.537",
            "| X4C-3 | Label-free: mimic 0.778, spikes 0.689; best set-B family lead-off 0.769 | **Does not hold** (lead-off beats spikes) |"):
    check(txt.replace("\u2212", "-") in plan, f"plan quotes: {txt[:60]}")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
