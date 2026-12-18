"""Deciding check, self-check: rebuild a sample of rows from the raw streams by another route (whole-recording
injection, loop-based physics, scipy nearest neighbours) and recompute every win rate without second_cue.py's code.
Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\checks\\verify_second_cue.py"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "caf" / "exp"), str(ROOT)]
import second_cue as sc  # noqa: E402  (constants, clean library and subject loader only)
from caf.data import inject  # noqa: E402

R = ROOT / "caf" / "results" / "second_cue"
SJ = json.loads((R / "summary.json").read_text(encoding="utf-8"))
C1 = json.loads((ROOT / "caf/results/local_shared/check1.json").read_text(encoding="utf-8"))
rows = {d: json.loads((R / f"{d}.json").read_text(encoding="utf-8")) for d in ("pamap2", "tep")}
fails = 0


def check(ok, msg):
    global fails
    print(f"{'OK ' if ok else 'BAD'} {msg}", flush=True)
    fails += not ok


# ---- the real changes are check 1's
P = rows["pamap2"]
realA = [r for r in P if r["set"] == "A" and r["kind"] == "real"]
want = sorted((x["subject"], x["change"], sc.IMU.index(x["sensor"])) for x in C1["pamap2"]["single"])
check(sorted((r["subject"], r["change"], r["m"]) for r in realA) == want, f"PAMAP2 set A = check 1's {len(want)} one-sensor changes")
n2 = round(C1["pamap2"]["by_count"][2] * C1["pamap2"]["n"])
check(sum(r["set"] == "B" and r["kind"] == "real" for r in P) == n2, f"PAMAP2 set B = check 1's {n2} two-sensor changes")
n1 = round(C1["tep"]["2 h"]["by_count"][1] * C1["tep"]["2 h"]["n"])
check(sum(r["kind"] == "real" for r in rows["tep"]) == n1, f"TEP set A = check 1's {n1} one-group changes at 2 h")
for d, fams in (("pamap2", sc.FAM_P), ("tep", sc.FAM_T)):
    n = defaultdict(int)
    for r in rows[d]:
        if r["set"] == "A" and r["kind"] in fams:
            n[r["case"], r["kind"]] += 1
    check(set(n.values()) == {10} and len(n) == len(fams) * SJ[d]["n_matched"], f"{d}: 10 draws per matched case and family")


# ---- win rates and operating points in plain Python
def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


for d, fams in (("pamap2", sc.FAM_P), ("tep", sc.FAM_T)):
    A = [r for r in rows[d] if r["set"] == "A"]
    real = {r["case"]: r for r in A if r["kind"] == "real"}
    for cue, j in SJ[d]["cues"].items():
        fam = []
        for f in fams:
            by = defaultdict(list)
            for r in A:
                if r["kind"] == f and r["kept"]:
                    t = real[r["case"]][cue]
                    by[r["case"]].append(1.0 if r[cue] > t else 0.5 if r[cue] == t else 0.0)
            fam.append(mean([mean(v) for v in by.values()]))
        blamed = mean([float(r[cue] > 1) for r in real.values()])
        ok = abs(mean(fam) - j["win"]) < 1e-12 and abs(blamed - j["real_blamed"]) < 1e-12
        ok &= all(a is None and b is None or abs(a - b) < 1e-12 for a, b in zip(fam, j["by_family"].values()))
        lo, v = j["ci"][0], [x for x in fam if x is not None]
        need = 5 if d == "pamap2" else 3
        verdict = ("works" if mean(fam) >= .8 and lo > .7 and sum(x >= .7 for x in v) >= need and j["minus_C0_ci"][0] > 0
                   else "partly" if lo > .5 and sum(x >= .8 for x in v) >= 2 else "no")
        check(ok and verdict == j["verdict"], f"{d} {cue}: win {mean(fam):.3f}, real changes blamed {blamed:.2f}, verdict {verdict}")


# ---- rebuild sampled PAMAP2 rows from the raw recording
def phys_loop(W):
    out = []
    for w in W:
        acc, gyr = w[:3], w[3:]
        nrm = [math.sqrt(sum(acc[c, t] ** 2 for c in range(3))) for t in range(256)]
        g = abs(math.sqrt(sum(float(acc[c].mean()) ** 2 for c in range(3))) - 9.81) / (0.981 + float(np.std(nrm)))
        box = np.ones(25) / 25
        al, wl = (np.stack([np.convolve(x, box, "valid") for x in z]) for z in (acc, gyr))
        da, tu = [], []
        for t in range(al.shape[1] - 10):
            a, o = al[:, t + 5], wl[:, t + 5]
            da.append((al[:, t + 10] - al[:, t]) / 0.1)
            tu.append([o[1] * a[2] - o[2] * a[1], o[2] * a[0] - o[0] * a[2], o[0] * a[1] - o[1] * a[0]])
        da, tu = np.array(da), np.array(tu)
        rm = lambda x: math.sqrt((x ** 2).sum(1).mean())                                           # noqa: E731
        d2 = w[:, 2:] - 2 * w[:, 1:-1] + w[:, :-2]
        out.append([g, rm(da + tu) / (rm(da) + rm(tu) + 0.5), -math.log10(min(x.std() for x in d2) + 1e-9),
                    max(max((x == x.max()).mean(), (x == x.min()).mean()) for x in w),
                    max(np.abs(x).max() / (np.median(np.abs(x)) + 1e-2) for x in d2)])
    return np.array(out)


def interp(x):
    x = x.copy()
    for c in range(x.shape[1]):
        b = np.isnan(x[:, c])
        x[b, c] = np.interp(np.flatnonzero(b), np.flatnonzero(~b), x[~b, c])
    return x


lib = sc.library()
thr = np.array(C1["pamap2"]["thr"])
rng = np.random.default_rng(5)
pool = [r for r in P if r["set"] == "A" and r["kind"] in sc.FAM_P]
pick = [pool[i] for f in sc.FAM_P for i in rng.choice([k for k, r in enumerate(pool) if r["kind"] == f and r["subject"] in (102, 104)], 4, replace=False)]
pick += [r for r in realA if r["subject"] in (102, 104)]
D = {s: sc.load_subject(s) for s in (102, 104)}
bad, worst = 0, 0.0
for r in pick:
    s, ci, m = r["subject"], int(r["case"].split("-")[1]), r["m"]
    d = D[s]
    X, nf, b0, b1 = d["X"].astype(float), d["nf"], d["bouts"][ci], d["bouts"][ci + 1]
    B = int(d["lab"][b1[0]])
    if r["kind"] == "real":
        Y, pre, post = X, b0[-16:], b1[8:24]
    else:
        a, b = int(b0[-24]) * 128, min(int(b0[-1]) * 128 + 256, len(X))
        p = inject.draw_params(r["kind"], np.random.default_rng([11, s, ci, m, sc.FAM_P.index(r["kind"]), r["draw"]]),
                               100, a, b - a, len(X), n_cols=6, groups=[[0, 1, 2], [3, 4, 5]])
        Y, _ = inject.inject(X, [inject.Fault(r["kind"], m, a, b, p)])
        pre, post = b0[-40:-24], b0[-16:]

    def med(Z, wins):
        f = []
        for w in wins:
            seg = np.nan_to_num(Z[w * 128:w * 128 + 256]).astype(np.float32)
            g = np.concatenate([seg.mean(0), np.log(1e-3 + np.abs(np.diff(seg, axis=0)).mean(0))], -1)   # (3, 12)
            g[nf[w] > 0.2] = np.nan
            f.append(g / d["sd"])
        return np.nanmedian(np.stack(f), 0)
    q = np.abs(med(Y, post) - med(X, pre)).max(1) / thr
    kept = r["kind"] == "real" or bool((q > 1).sum() == 1 and q[m] > 1)
    if r["kind"] != "real" and kept != r["kept"]:
        bad += 1
        continue
    if not kept:
        continue
    xi = interp(Y[:, m])
    W = np.stack([xi[w * 128:w * 128 + 256].T for w in post if nf[w, m] <= 0.2])
    pat = np.median(np.concatenate([W.mean(-1), np.log(1e-3 + np.abs(np.diff(W, axis=-1)).mean(-1))], -1), 0)
    phy = np.median(phys_loop(W), 0)
    k = (lib["s"] != s) & (lib["m"] == m) & (lib["act"] != B)
    from scipy.spatial.distance import cdist
    L, own, ph = lib["pat"][k], lib["s"][k], lib["phy"][k]
    z = L.std(0) + 1e-9
    DD = cdist(L / z, L / z)
    DD[own[:, None] == own[None]] = np.inf
    c1 = np.sort(cdist(pat[None] / z, L / z)[0])[:5].mean() / np.quantile(np.sort(DD, 1)[:, :5].mean(1), 0.99)
    c2 = max((phy[i] - np.median(ph[:, i])) / max(np.quantile(ph[:, i], 0.99) - np.median(ph[:, i]), 1e-9) for i in range(5))
    e = max(abs(c1 - r["C1"]) / max(c1, 1), abs(c2 - r["C2"]) / max(abs(c2), 1), abs(q[m] - r["C0"]) / max(q[m], 1))
    worst = max(worst, e)
check(bad == 0 and worst < 1e-3, f"{len(pick)} PAMAP2 rows rebuilt from raw streams: {bad} kept-flag mismatches, worst relative gap {worst:.1e}")
print(f"\n{fails} BAD")
sys.exit(1 if fails else 0)
