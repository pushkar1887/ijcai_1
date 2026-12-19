"""Independent check of the VOUCH failure study (TEP and ICU). Recomputes the headline numbers from the saved per-episode outcomes, the limits
from their definition, and redoes sample TEP and ICU decisions with a plain least-squares implementation that shares no scoring code.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_study.py
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

bad = []


def check(name, ok, note=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  ({note})" if note else ""))
    if not ok:
        bad.append(name)


def brute_limit(worlds, al):
    K = len(worlds)
    for c in sorted({x for w in worlds for x in w}):
        if 1 / (K + 1) + sum(np.mean(np.array(w) > c) for w in worlds) / (K + 1) <= al + 1e-9:
            return c
    return np.inf


def plain_scores(q, pats):
    """Vouch score by explicit least squares: pats = list of (P, r) arrays."""
    e = np.array([np.linalg.norm(q - P @ np.linalg.lstsq(P, q, rcond=None)[0]) for P in pats])
    return np.array([np.delete(e, m).min() / (1 + e[m]) for m in range(len(e))])


# ------------------------------------------------------------------------------------------------ TEP
import study_tep as t  # noqa: E402

R = json.loads((t.OUT / "folds.json").read_text())
T = json.loads((t.OUT / "table.json").read_text())
z = np.load(ROOT / "data" / "proc" / "tep" / "study_eps.npz")
E, names = z["eps"], list(z["steps"])
worst = 0
for key, row in ((k, v) for k, v in T.items() if "|" in k):
    n, al = key.split("|")
    ai = int(np.argmin([abs(float(al) - x) for x in t.ALPHAS]))
    e = E[(E[:, 0] == names.index(n)) & (E[:, 1] == ai)]
    d = [np.mean((e[e[:, 2] == w][:, 6] == e[e[:, 2] == w][:, 4]).astype(int) - (e[e[:, 2] == w][:, 7] == e[e[:, 2] == w][:, 4])) for w in np.unique(e[:, 2]) if w]
    fb = [np.mean([q["any"] for f in R for q in f["false"][n][ai] if q["world"] == w]) for w in range(1, 21)]
    worst = max(worst, abs(np.mean(d) - row["net"]), abs(np.mean(fb) - row["false"]))
check("TEP: net right and false blame recomputed from episodes", worst < 1e-9, f"largest gap {worst:.1e}")
check("TEP: fault 6 has no sensor-fault episode, every other fault has", set(np.unique(E[:, 2])) == set(range(21)) - {6})
gap = max(abs(brute_limit(list(f["worlds"][n].values()), al) - f["limits"][n][ai]) for f in R for n in names for ai, al in enumerate(t.ALPHAS) if np.isfinite(f["limits"][n][ai]))
check("TEP: limits follow their definition", gap < 6e-4, f"largest gap {gap:.1e}; saved peaks are rounded to 3 decimals")

Z, f, r, live = t.load()
k, name, ai = 3, "T6 W=2", 1
res, c = R[k], R[k]["limits"][name][ai]
A = t.rows(t.hourly(Z))
N, ref = t.noise(Z[(f == 0) & (r <= 40)])
N, _ = t.noise(Z, ref)
ok = np.arange(1, t.HOURS) < live[:, None]
fo = t.Fold(A, N, ok, f, r, [0] + [w for w in range(1, 21) if w not in t.FOLDS[k]])
W = fo.train
inv = t.VARS + [v + "(t-1)" for v in t.VARS] + ["1"]
gap = 0
for j in range(0, t.J, 4):
    for b, kind in enumerate(("level", "spread")):
        S = [inv.index(v) for v in res["partners"][t.VARS[j]][kind]] + [t.CONST]
        X = [A[b][(f == w) & (r <= 40)][ok[(f == w) & (r <= 40)]] for w in W]
        X = np.concatenate([x / np.sqrt(len(x)) for x in X])                     # equal weight per world
        co = np.linalg.lstsq(X[:, S], X[:, j], rcond=None)[0]
        gap = max(gap, np.abs(X[:, S] @ (co + fo.D[b][j, S])).max() * np.sqrt(len(X) / len(W)))
check("TEP: relation fits equal plain least squares", gap < 0.02, f"largest prediction gap {gap:.1e} normal SDs")
D, s = fo.D, fo.s
P2 = [np.stack([np.concatenate([(D[0][:, m] + D[0][:, 52 + m]) / s[0], np.zeros(41)]), np.concatenate([np.zeros(41), (D[1][:, m] + D[1][:, 52 + m]) / s[1]])], 1) for m in range(41)]
P1 = [np.eye(41)[:, [m]] for m in range(41)]
g, same, tot = np.random.default_rng(5), 0, 0
for w, run, j, fam in [(9, 41, 10, "bias6"), (4, 45, 8, "bias10"), (19, 42, 6, "stuck"), (14, 47, 24, "bias10"), (0, 43, 12, "drift6"), (9, 50, 0, "bias10"), (4, 48, 21, "stuck")]:
    i = int(np.flatnonzero((f == w) & (r == run))[0])
    h = [4, 8, 12][(run - 41) % 3]
    sg = 1.0 if (run + j) % 2 == 0 else -1.0
    y = Z[i].copy()
    if fam == "stuck":
        y[h * 20:, j] = y[h * 20 - 1, j]
    elif fam == "drift6":
        y[h * 20:, j] += sg * 6 * np.minimum(np.arange(1, 480 - h * 20 + 1) / 160, 1)
    else:
        y[h * 20:, j] += sg * float(fam[4:])
    m, l = np.array([y[20 * u: 20 * u + 20].mean(0) for u in range(24)]), np.log(np.array([y[20 * u: 20 * u + 20].std(0) for u in range(24)]) + .05)
    d = np.diff(y, axis=0, prepend=y[:1])
    sc = []
    for u in range(1, 24):
        q = np.concatenate([(np.r_[v[u], v[u - 1], 1] @ D[b].T) / s[b] for b, v in enumerate((m, l))])
        fl = np.maximum(fo.base - np.log(d[20 * u: 20 * u + 20].std(0) / ref + .02)[:41], 0) / s[2]
        a = plain_scores(q, P2)
        a[t.EDGE] = 0
        sc.append(np.maximum(a, plain_scores(fl, P1)) if ok[i, u - 1] else np.zeros(41))
    sc = np.array(sc)
    hold = np.array([sc[u - 2: u + 1].min(0) if u >= 2 else np.full(41, -np.inf) for u in range(23)])
    hit = [int(hold[u].argmax()) for u in range(h - 1, h + 7) if hold[u].max() > c]
    mine = hit[0] if hit else -1
    e = E[(E[:, 0] == names.index(name)) & (E[:, 1] == ai) & (E[:, 2] == w) & (E[:, 3] == run) & (E[:, 4] == j) & (E[:, 5] == t.FAMS.index(fam))]
    q = e if w else e[[0]]
    tot += 1
    same += mine in q[:, 6] if not w else int(mine == q[0, 6])
check("TEP: sample decisions redone by explicit least squares", same == tot, f"{same} of {tot}")

# ------------------------------------------------------------------------------------------------ ICU
import study_icu as u  # noqa: E402

T = json.loads((u.OUT / "table.json").read_text())
worst = 0
for step in u.STEPS:
    z = np.load(u.CACHE.with_name(f"study_icu_{step}.npz"))
    for al in ("0.05", "0.10", "0.20"):
        row = T[f"{step}|{al}"]
        net = (z[f"hit_{al}"] - z[f"null_{al}"]).mean(1)
        worst = max(worst, abs(z[f"T_{al}"][z["true"]].mean() - row["false_true_alarm"]), abs(z[f"T_{al}"][~z["true"]].mean() - row["blamed_false_alarm"]))
        for w in ("alarm", "calm"):
            v = [np.mean([net[(z["when"] == w) & (z["fam"] == n) & ((z["ch"] < 2) == e)].mean() for e in ((True, False) if n in u.FAM_P else (True,))]) for n in u.FAM_E]
            worst = max(worst, abs(np.mean(v) - row["net"][w]))
check("ICU: net right and false blame recomputed from episodes", worst < 1e-9, f"largest gap {worst:.1e}")
RR = pickle.loads(u.CACHE.read_bytes())
same = tot = 0
for q in [x for x in RR if x["true"]][::40]:
    e, who = u.errors(q["rel"]["alarm"], q["ins"]["alarm"], q, ("each", "in"), np.full((4, 5), .1))
    e = np.nan_to_num(e)
    a = plain_scores(e, [np.diag(who[:, m].astype(float)) for m in range(4)])
    from caf import vouch
    b = vouch.scores(e[None], np.stack([np.diag(who[:, m].astype(float)) for m in range(4)]))[0]
    same, tot = same + int(np.allclose(a, b, atol=1e-6)), tot + 1
check("ICU: scores equal explicit least squares", same == tot, f"{same} of {tot} records")
B = pickle.loads((u.x6.PROC / "x06_beats.pkl").read_bytes())
worst = 0
for q in RR[::75]:
    b = B[q["record"]]
    if "PLETH" in b and np.isfinite(q["delays"][2]):
        d, win = q["delays"][2], (284.0, 300.0)
        P, H = b["PLETH"], b["ecg0"]
        p = [x for x in P if win[0] <= x < win[1] and x - d + .12 < 300]
        n = sum(not any(abs(y - (x - d)) <= .12 for y in H) for x in p)
        worst = max(worst, abs(n - q["rel"]["alarm"][2, 2]) + abs(len(p) - q["rel"]["alarm"][2, 3]))
check("ICU: pulse-without-heartbeat counts recounted beat by beat", worst == 0)
print("\nALL PASS" if not bad else f"\n{len(bad)} FAILED: {bad}")
