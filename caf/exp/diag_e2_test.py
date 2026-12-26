"""E2 diagnosis tables (plan 10, E2; written down on 2026-12-26 before it ran). Reads data/proc/diag_e2/ and data/proc/e2/ only.

Stages are read as in the E2 test: a run (HuGaDB recording, LBNL day) is blamed if a score passes the cut anywhere in it; every probe has its
own cut grid per fold (caf/diag.grid of its healthy left-out peaks; the baselines' grids of E2), aligned by index, and a stage's share is the
best one over the cuts whose measured false blame (HuGaDB: share of a person's healthy recordings, mean over people; LBNL: share of an
equipment case's days, mean over cases) is at most 0.10 (E2 interpolates to exactly 0.10 on its own grid, so it can differ a little). "Unseen"
uses every probe at its most sensitive such cut. H1 to H5 are judged by the rules written in plan 10 before the run.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\diag_e2_test.py      -> caf/results/e2/diag_e2.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import diag  # noqa: E402
from caf.fields import imu  # noqa: E402

KEEP, E2DIR, OUT, AT = ROOT / "data" / "proc" / "diag_e2", ROOT / "data" / "proc" / "e2", ROOT / "caf" / "results" / "e2" / "diag_e2.txt", 0.10
BETWEEN = ("acc mean x", "acc mean y", "acc mean z", "log acc energy", "log rotation energy")
COPY = ("acc copy", "gyro copy")
SA, LOOP = 1, ("SA_TEMPSPT", "CHWC_VLV_DM")


def own_name(k):
    """'between3_p95' -> 'log acc energy (p95)'."""
    base, q = k.rsplit("_", 1)
    kind, c = base.rstrip("0123456789"), int(base[len(base.rstrip("0123456789")):])
    return f"{(BETWEEN if kind == 'between' else imu.CHECKS if kind == 'inside' else COPY)[c]} ({q})"


def e2_probes(data, k, names=None):
    """E2's baselines of fold k: {probe: (peak (runs, M), cut grid)}; each learned seed is its own probe."""
    out = {}
    for what in ("classic", "learned"):
        p = E2DIR / f"{data}_{what}_{k}.pkl"
        if not p.exists():
            continue
        r = pickle.loads(p.read_bytes())
        if names is not None:
            assert (r["name"] == names).all(), "E2 and the diagnosis hold different runs"
        for q, v in r["peak"].items():
            out[f"{q[0].split()[0]}{' ' + q[0].rsplit(' ', 1)[1] if q[0][-3:-1] == ' s' else ''}"] = (v, r["cuts"][q])
    return out


def fb_curve(blamed, groups):
    """blamed (C, runs) bool, groups: list of index arrays (one per healthy group) -> (C,) mean over groups of the share blamed."""
    return np.mean([blamed[:, g].mean(1) for g in groups if len(g)], 0)


def best(fb, val):
    ok = fb <= AT + 1e-12
    return float(val[ok].max()) if ok.any() else 0.0


def sensitive(fb):
    """Index of the most sensitive cut at false blame <= AT (the largest such false blame), or None."""
    ok = np.flatnonzero(fb <= AT + 1e-12)
    return int(ok[np.argmax(fb[ok])]) if len(ok) else None


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    r = np.argsort(np.argsort(np.r_[pos, neg], kind="stable"), kind="stable").astype(float)
    x = np.r_[pos, neg]                                                     # average ranks for ties
    for u in np.unique(x):
        i = x == u
        if i.sum() > 1:
            r[i] = r[i].mean()
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg)))


def sep(a):
    return np.nan if not np.isfinite(a) else max(a, 1 - a)


# ------------------------------------------------------------------------------------------------ HuGaDB
def hugadb(L):
    D = [pickle.loads((KEEP / f"hugadb_{k}.pkl").read_bytes()) for k in range(11)]
    st = pickle.loads((KEEP / "stats.pkl").read_bytes())
    units = st["units"]
    L.append(f"== HuGaDB: {len(D)} people with mixed recordings; VOUCH-3 equal to E2's outcome files in every fold (the runner stops otherwise) ==")
    # probes: (values per run, grid) per fold
    P = {"VOUCH-3": [], "VOUCH-3 one fit": [], "alarm": [], "stand-out alarm": []}
    base = {}
    for k, d in enumerate(D):
        g = diag.grid(d["peaks"])
        P["VOUCH-3"].append((d["peak_all"].max(1), g))
        P["VOUCH-3 one fit"].append((d["peak_one"].max(1), g))
        P["alarm"].append((d["alarm"], diag.grid(d["alarm_peaks"])))
        P["stand-out alarm"].append((d["contrast"], diag.grid(d["contrast_peaks"])))
        for q, (pk, c) in e2_probes("hugadb", k, d["names"]).items():
            base.setdefault(q, []).append((pk.max(1), c))
    H = [np.flatnonzero(d["kind"] == "healthy") for d in D]
    Mx = [np.flatnonzero(d["kind"] == "mixed") for d in D]
    allp = P | base

    def blamed(q):
        return [v[None] > c[:, None] for v, c in allp[q]]

    FB = {q: np.mean([b[:, h].mean(1) for b, h in zip(blamed(q), H) if len(h)], 0) for q in allp}

    def stage(q, f):
        """Best share over the cuts of probe q at false blame <= AT; f(k, c) -> bool per run."""
        C = len(allp[q][0][1])
        val = np.array([np.mean([f(k, c)[Mx[k]].mean() for k in range(len(D))]) for c in range(C)])
        return best(FB[q], val), val

    lab = [d["label"] for d in D]
    right = lambda nm, lb: (nm & (lb == 1)).any(1) & ~(nm & (lb == 0)).any(1)                          # noqa: E731
    S = {}
    S["seen: VOUCH-3 blames a unit"], _ = stage("VOUCH-3", lambda k, c: D[k]["peak_all"].max(1) > P["VOUCH-3"][k][1][c])
    S["seen: alarm"], _ = stage("alarm", lambda k, c: D[k]["alarm"] > P["alarm"][k][1][c])
    S["seen: stand-out alarm"], _ = stage("stand-out alarm", lambda k, c: D[k]["contrast"] > P["stand-out alarm"][k][1][c])
    S["a listed-broken unit clears VOUCH-3's cut"], _ = stage("VOUCH-3", lambda k, c: ((D[k]["peak_all"] > P["VOUCH-3"][k][1][c]) & (lab[k] == 1)).any(1))
    S["right, one fit"], _ = stage("VOUCH-3 one fit", lambda k, c: right(D[k]["peak_one"] > P["VOUCH-3"][k][1][c], lab[k]))
    S["right, every fit (VOUCH-3)"], _ = stage("VOUCH-3", lambda k, c: right(D[k]["peak_all"] > P["VOUCH-3"][k][1][c], lab[k]))
    pp = lambda f: float(np.mean([f(k)[Mx[k]].mean() for k in range(len(D))]))                         # noqa: E731
    S["the unit that stands out is a listed-broken one"] = pp(lambda k: (lab[k][np.arange(len(lab[k])), D[k]["standout"]] == 1) & (D[k]["standout_v"] > 0))
    S["the gate lets a listed-broken unit score"] = pp(lambda k: (D[k]["gate"] & (lab[k] == 1)).any(1))
    S["right at the promised limit"] = pp(lambda k: right(D[k]["peak_all"] > D[k]["limit"], lab[k]))
    seen_any, seen_v = [np.zeros(len(d["kind"]), bool) for d in D], [np.zeros(len(d["kind"]), bool) for d in D]
    for q in allp:
        c = sensitive(FB[q])
        if c is None:
            continue
        for k, (v, g) in enumerate(allp[q]):
            seen_any[k] |= v > g[c]
            if q in P:
                seen_v[k] |= v > g[c]
    S["seen by VOUCH-3 or its alarms"] = pp(lambda k: seen_v[k])
    S["unseen by every probe (alarms, VOUCH-3, B1 to B7)"] = pp(lambda k: ~seen_any[k])
    L.append("  Stages, share of the 182 mixed recordings (mean over people), at measured false blame <= 0.10 unless noted:")
    for q in ("seen by VOUCH-3 or its alarms", "seen: alarm", "seen: stand-out alarm", "seen: VOUCH-3 blames a unit",
              "the unit that stands out is a listed-broken one", "the gate lets a listed-broken unit score", "a listed-broken unit clears VOUCH-3's cut",
              "right, one fit", "right, every fit (VOUCH-3)", "right at the promised limit", "unseen by every probe (alarms, VOUCH-3, B1 to B7)"):
        L.append(f"    {q:58s} {S[q]:.3f}")
    # ---- H1: what sets the healthy left-out peaks
    top, alln, lim_n = [], 0, 0
    for d in D:
        for (w, n, pk, m, kind, nw, share, chk) in d["behind"]:
            alln += 1
            if pk >= d["limit"]:
                top.append((m, kind, nw, share, chk))
    lim_n = len(top)
    L.append(f"  H1: healthy left-out recordings whose peak reaches the promised limit: {lim_n} of {alln}; what sets them (largest part at the binding window):")
    if top:
        kinds = [t[1] for t in top]
        for kd in sorted(set(kinds), key=kinds.count, reverse=True):
            L.append(f"    kind {kd:8s} {kinds.count(kd) / lim_n:.3f}")
        us = [t[0] for t in top]
        L.append("    unit: " + ", ".join(f"{units[u]} {us.count(u) / lim_n:.3f}" for u in range(6)))
        ins = [imu.CHECKS[t[4]] for t in top if t[1] == "inside" and t[4] >= 0]
        if ins:
            L.append("    inside check (of the inside ones): " + ", ".join(f"{c} {ins.count(c) / len(ins):.3f}" for c in sorted(set(ins), key=ins.count, reverse=True)))
        h1 = np.mean([t[1] == "inside" and t[0] in (0, 3) and t[4] >= 0 and imu.CHECKS[t[4]] in ("flat_top", "range") for t in top])
    else:
        h1 = 0.0
    hr = [r for r in st["hugadb"] if r["kind"] == "healthy"]
    L.append("    accelerometer at full scale (2 g), healthy recordings, per unit: median share of samples; share of recordings with at least 5%:")
    L.append("    " + "; ".join(f"{units[u]} {np.median([r['raw']['a_full'] for r in hr if r['unit'] == u]):.3f} / "
                               f"{np.mean([r['raw']['a_full'] >= 0.05 for r in hr if r['unit'] == u]):.3f}" for u in range(6)))
    L.append(f"  H1 (written rule: most top peaks set by the inside kind at a foot, range or flat top largest): share {h1:.3f} -> {'YES' if h1 > 0.5 else 'no'}")
    # ---- H2 / H3: per unit recording
    fold_num, extra = {}, {}
    for d in D:
        for n, name in enumerate(d["names"]):
            for m in range(6):
                fold_num[name, m] = {f"z {kd}": d["z95"][kd][n, m] for kd in d["z95"]} | {"VOUCH-3 score": d["peak_all"][n, m]}
                extra[name, m] = (d["peak_all"][n, m] / d["limit"], bool(d["gate"][n, m]))
    rows = st["hugadb"]
    raw_keys = list(rows[0]["raw"])
    own_keys = list(rows[0]["own"])
    fkeys = sorted({q for v in fold_num.values() for q in v})
    val = lambda r, q: r["raw"][q] if q in r["raw"] else r["own"][q] if q in r["own"] else fold_num.get((r["name"], r["unit"]), {}).get(q, np.nan)   # noqa: E731
    pos = [r for r in rows if r["kind"] == "mixed" and r["label"] == 1]
    negA = [r for r in rows if r["kind"] == "mixed" and r["label"] == 0]
    negB = [r for r in rows if r["kind"] == "healthy"]
    pos = [r for r in pos if (r["name"], r["unit"]) in fold_num]
    negA = [r for r in negA if (r["name"], r["unit"]) in fold_num]
    A = {q: (auc([val(r, q) for r in pos], [val(r, q) for r in negA]), auc([val(r, q) for r in pos], [val(r, q) for r in negB]))
         for q in raw_keys + own_keys + fkeys}
    L.append(f"  H2: separation of {len(pos)} listed-broken from {len(negA)} listed-healthy gyroscope units of the same recordings (AUC = P(broken > "
             f"healthy); against the {len(negB)} units of healthy recordings in brackets). Raw statistics of the unit:")
    fam_raw = sorted(raw_keys, key=lambda q: -np.nan_to_num(sep(A[q][0])))
    fam_v = sorted(own_keys + fkeys, key=lambda q: -np.nan_to_num(sep(A[q][0])))
    for q in fam_raw:
        L.append(f"    {q:36s} {A[q][0]:.3f} ({A[q][1]:.3f})")
    L.append("    VOUCH's own numbers (median or 95% quantile over the recording), VOUCH-3's scaled errors and its score, best 10:")
    for q in fam_v[:10]:
        L.append(f"    {(own_name(q) if q in own_keys else q):36s} {A[q][0]:.3f} ({A[q][1]:.3f})")
    br, bv = sep(A[fam_raw[0]][0]), sep(A[fam_v[0]][0])
    L.append(f"  H2 (written rule: best raw statistic separates by 0.10 or more better than VOUCH's best number): {br:.3f} against {bv:.3f} -> "
             f"{'YES' if br - bv >= 0.10 else 'no'}")
    ref = {}
    for r in negB:
        ref.setdefault((r["unit"], r["activity"]), []).append(r)
        ref.setdefault((r["unit"], None), []).append(r)
    qs = raw_keys + own_keys
    lohi = {}
    for key, rs in ref.items():
        X = np.array([[val(r, q) for q in qs] for r in rs], float)
        with np.errstate(all="ignore"):
            lohi[key] = (np.nanquantile(X, .005, 0), np.nanquantile(X, .995, 0), len(rs))

    def flagged(r):
        key = (r["unit"], r["activity"]) if lohi.get((r["unit"], r["activity"]), (0, 0, 0))[2] >= 20 else (r["unit"], None)
        lo, hi, _ = lohi[key]
        x = np.array([val(r, q) for q in qs], float)
        return bool(((x < lo) | (x > hi))[np.isfinite(x) & np.isfinite(lo) & np.isfinite(hi)].any())
    fp, fn_ = np.mean([flagged(r) for r in pos]), np.mean([flagged(r) for r in negA])
    L.append(f"  H3: outside the healthy range (0.5% to 99.5%, same unit and activity) of any of {len(qs)} statistics: listed-broken {fp:.3f}, "
             f"listed-healthy of the same recordings {fn_:.3f}")
    L.append(f"  H3 (written rule: at most half of the listed-broken outside): {fp:.3f} -> {'YES' if fp <= 0.5 else 'no'}")
    # ---- added after the first tables were read (description only, no rule): position confound and the listed-healthy gyroscopes
    L.append(f"  Added after the first tables (description): listed-broken per unit {[sum(r['unit'] == u for r in pos) for u in range(6)]}, "
             f"listed-healthy per unit {[sum(r['unit'] == u for r in negA) for u in range(6)]} (units: {', '.join(units)})")

    def strat(q):
        a_, w_ = [], []
        for u in range(6):
            P_, N_ = [val(r, q) for r in pos if r["unit"] == u], [val(r, q) for r in negA if r["unit"] == u]
            x = auc(P_, N_)
            if np.isfinite(x):
                a_.append(x), w_.append(len(P_) * len(N_))
        return float(np.average(a_, weights=w_))
    L.append("    AUC within each unit position (pair-weighted), the best 3 of each family: " + "; ".join(
        f"{(own_name(q) if q in own_keys else q)} {strat(q):.3f}" for q in fam_raw[:3] + fam_v[:3]))
    p99 = {u: np.nanquantile([r["raw"]["g_sd_max"] for r in negB if r["unit"] == u], .99) for u in range(6)}
    for nm, R in (("listed-broken", pos), ("listed-healthy, mixed recordings", negA), ("healthy recordings", negB)):
        L.append(f"    {nm:34s} gyroscope saturated in at least 1% of samples {np.mean([r['raw']['g_sat'] >= 0.01 for r in R]):.3f}; "
                 f"largest axis SD above the 99% of healthy recordings (same unit) {np.mean([r['raw']['g_sd_max'] > p99[r['unit']] for r in R]):.3f}")
    L.append("    VOUCH-3 per unit (95% quantile over the recording of the largest scaled error of the unit, 1 = healthy 99% scale), median: between, "
             "inside, copy; score / promised limit, median; share above the limit; share with the gate open")
    satd = lambda r: r["raw"]["g_sat"] >= 0.01                                                         # noqa: E731
    for nm, R in (("saturated listed-broken", [r for r in pos if satd(r)]), ("other listed-broken", [r for r in pos if not satd(r)]),
                  ("saturated listed-healthy, mixed", [r for r in negA if satd(r)]), ("units of healthy recordings", negB)):
        R = [r for r in R if (r["name"], r["unit"]) in extra]
        z = np.array([[val(r, f"z {kd}") for kd in ("between", "inside", "copy")] for r in R], float)
        x = np.array([extra[r["name"], r["unit"]] for r in R], float)
        L.append(f"    {nm:34s} n {len(R):4d}: {np.nanmedian(z[:, 0]):.2f}, {np.nanmedian(z[:, 1]):.2f}, {np.nanmedian(z[:, 2]):.2f}; "
                 f"{np.median(x[:, 0]):.3f}; {np.mean(x[:, 0] > 1):.3f}; {np.mean(x[:, 1]):.3f}")
    # ---- B5: which signal carries its blame
    b5 = [pickle.loads((KEEP / f"b5_{k}.pkl").read_bytes()) for k in range(11)] if all((KEEP / f"b5_{k}.pkl").exists() for k in range(11)) else None
    if b5:
        e2b5 = [e2_probes("hugadb", k)["B5 s0"] for k in range(11)]
        cor = np.corrcoef(np.concatenate([b["unit"].ravel() for b in b5]), np.concatenate([e[0].ravel() for e in e2b5]))[0, 1]
        blm = [b["unit"].max(1)[None] > e[1][:, None] for b, e in zip(b5, e2b5)]
        fb = np.mean([x[:, h].mean(1) for x, h in zip(blm, H) if len(h)], 0)
        c = sensitive(fb)
        nb, gy, ax, nh, gh = 0, 0, [0, 0, 0], 0, 0
        named_b5 = set()
        for k, b in enumerate(b5):
            for n in Mx[k]:
                for m in range(6):
                    if b["unit"][n, m] <= e2b5[k][1][c]:
                        continue
                    s6 = b["sig"][n, m * 6:(m + 1) * 6]
                    top_ = int(np.argmax(s6))
                    if lab[k][n, m] == 1:
                        nb += 1
                        named_b5.add((D[k]["names"][n], m))
                        if top_ >= 3:
                            gy += 1
                            ax[top_ - 3] += 1
                    elif lab[k][n, m] == 0:
                        nh += 1
                        gh += top_ >= 3
        rel = max(b["e2_max_rel"] for b in b5)
        L.append(f"  B5 rerun (seed 0, every signal's error kept, held as E2; correlation with E2's B5 seed 0 {cor:.4f}, largest relative difference "
                 f"{rel:.2g}), at its most sensitive cut with false blame <= 0.10:")
        L.append(f"    listed-broken units named {nb} of {len(pos)}; of those, the largest error is on the gyroscope in {gy / max(nb, 1):.3f} "
                 f"(axes x, y, z: {ax[0]}, {ax[1]}, {ax[2]}); listed-healthy units named {nh}, on the gyroscope in {gh / max(nh, 1):.3f}")
        top3 = fam_raw[:3]
        L.append("    medians, listed-broken named by B5 / not named: " + "; ".join(
            f"{q} {np.nanmedian([val(r, q) for r in pos if (r['name'], r['unit']) in named_b5]):.3g} / "
            f"{np.nanmedian([val(r, q) for r in pos if (r['name'], r['unit']) not in named_b5]):.3g}" for q in top3))
    # ---- B7: what it catches
    named7 = {}
    for sd in ("B7 s0", "B7 s1", "B7 s2"):
        blm = [v[None] > g[:, None] for v, g in base[sd]]
        c = sensitive(np.mean([x[:, h].mean(1) for x, h in zip(blm, H) if len(h)], 0))
        for k in range(len(D)):
            pk, g = e2_probes("hugadb", k)[sd]
            for n in Mx[k]:
                for m in range(6):
                    if lab[k][n, m] == 1 and pk[n, m] > g[c]:
                        named7[D[k]["names"][n], m] = named7.get((D[k]["names"][n], m), 0) + 1
    n7 = {key for key, x in named7.items() if x >= 2}
    L.append(f"  B7: listed-broken units named by at least 2 of its 3 seeds at their most sensitive cut with false blame <= 0.10: {len(n7)} of {len(pos)}")
    L.append("    medians, named / not named: " + "; ".join(
        f"{(own_name(q) if q in own_keys else q)} {np.nanmedian([val(r, q) for r in pos if (r['name'], r['unit']) in n7]):.3g} / "
        f"{np.nanmedian([val(r, q) for r in pos if (r['name'], r['unit']) not in n7]):.3g}" for q in fam_raw[:3] + fam_v[:3]))
    L.append("")
    return dict(h1=h1, h2=(br, bv), h3=fp)


# ------------------------------------------------------------------------------------------------ LBNL
def lbnl(L):
    from caf.data import fresh
    D = [pickle.loads((KEEP / f"lbnl_{k}.pkl").read_bytes()) for k in range(3)]
    st = pickle.loads((KEEP / "stats.pkl").read_bytes())
    names = fresh.LBNL["sensors"] + fresh.LBNL["inputs"]
    V, J = D[0]["V"], D[0]["J"]
    L.append("== LBNL: 4 supply-air temperature bias cases (each scored by all 3 folds), 12 equipment-fault cases; VOUCH-3 equal to E2's outcome "
             "files in every fold ==")
    use = [d["ok"] >= 12 for d in D]
    P = {"VOUCH-3": [], "VOUCH-3 one fit": [], "alarm": [], "stand-out alarm": []}
    base = {}
    for k, d in enumerate(D):
        g = diag.grid(d["peaks"])
        P["VOUCH-3"].append((d["peak_all"].max(1), g))
        P["VOUCH-3 one fit"].append((d["peak_one"].max(1), g))
        P["alarm"].append((d["alarm"], diag.grid(d["alarm_peaks"])))
        P["stand-out alarm"].append((d["contrast"], diag.grid(d["contrast_peaks"])))
        for q, (pk, c) in e2_probes("lbnl", k).items():
            base.setdefault(q, []).append((pk.max(1), c, pk))
    allp = P | {q: [(a, b) for a, b, _ in v] for q, v in base.items()}
    eq_groups = [[np.flatnonzero(use[k] & (d["world"] == w)) for w in np.unique(d["world"][d["kind"] == "equip"])] for k, d in enumerate(D)]
    bias_cases = sorted(np.unique(D[0]["world"][D[0]["kind"] == "bias"]))

    def fb(q):
        C = len(allp[q][0][1])
        out = []
        for k in range(3):
            v, g = allp[q][k]
            b = v[None] > g[:, None]
            out += [b[:, i].mean(1) for i in eq_groups[k] if len(i)]
        return np.mean(out, 0) if out else np.zeros(C)
    FB = {q: fb(q) for q in allp}

    def bias_share(f, C):
        """f(k, c) -> bool per day; per bias case the mean over its usable days, averaged over the folds, then over the 4 cases -> (C,)."""
        out = np.zeros(C)
        for c in range(C):
            per = []
            for w in bias_cases:
                per.append(np.mean([f(k, c)[use[k] & (D[k]["world"] == w)].mean() for k in range(3)]))
            out[c] = np.mean(per)
        return out

    def stage(q, f):
        return best(FB[q], bias_share(f, len(allp[q][0][1])))
    only = lambda nm: nm[:, SA] & ~np.delete(nm, SA, 1).any(1)                                         # noqa: E731
    S = {}
    S["seen: VOUCH-3 blames a sensor"] = stage("VOUCH-3", lambda k, c: D[k]["peak_all"].max(1) > P["VOUCH-3"][k][1][c])
    S["seen: alarm"] = stage("alarm", lambda k, c: D[k]["alarm"] > P["alarm"][k][1][c])
    S["seen: stand-out alarm"] = stage("stand-out alarm", lambda k, c: D[k]["contrast"] > P["stand-out alarm"][k][1][c])
    S["the supply-air temperature clears VOUCH-3's cut"] = stage("VOUCH-3", lambda k, c: D[k]["peak_all"][:, SA] > P["VOUCH-3"][k][1][c])
    S["right, one fit"] = stage("VOUCH-3 one fit", lambda k, c: only(D[k]["peak_one"] > P["VOUCH-3"][k][1][c]))
    S["right, every fit (VOUCH-3)"] = stage("VOUCH-3", lambda k, c: only(D[k]["peak_all"] > P["VOUCH-3"][k][1][c]))
    one = lambda f: float(bias_share(lambda k, c: f(k), 1)[0])                                         # noqa: E731
    S["the sensor that stands out is the supply-air temperature"] = one(lambda k: (D[k]["standout"] == SA) & (D[k]["standout_v"] > 0))
    S["the gate lets the supply-air temperature score"] = one(lambda k: D[k]["gate"][:, SA])
    S["right at the promised limit"] = one(lambda k: only(D[k]["peak_all"] > D[k]["limit"]))
    seen_any = [np.zeros(len(d["kind"]), bool) for d in D]
    seen_v = [np.zeros(len(d["kind"]), bool) for d in D]
    for q in allp:
        c = sensitive(FB[q])
        if c is None:
            continue
        for k, (v, g) in enumerate(allp[q]):
            seen_any[k] |= v > g[c]
            if q in P:
                seen_v[k] |= v > g[c]
    S["seen by VOUCH-3 or its alarms"] = one(lambda k: seen_v[k])
    S["unseen by every probe (alarms, VOUCH-3, B1 to B7)"] = one(lambda k: ~seen_any[k])
    L.append("  Stages, share of the bias days (days with at least 12 usable hours), at measured false blame <= 0.10 unless noted:")
    for q in ("seen by VOUCH-3 or its alarms", "seen: alarm", "seen: stand-out alarm", "seen: VOUCH-3 blames a sensor",
              "the sensor that stands out is the supply-air temperature", "the gate lets the supply-air temperature score",
              "the supply-air temperature clears VOUCH-3's cut", "right, one fit", "right, every fit (VOUCH-3)", "right at the promised limit",
              "unseen by every probe (alarms, VOUCH-3, B1 to B7)"):
        L.append(f"    {q:58s} {S[q]:.3f}")
    # ---- H4: partners and relation errors
    col = lambda c: names[c] if c < V else f"{names[c - V]} (hour before)" if c < 2 * V else "constant"   # noqa: E731
    loop_every = True
    for d in D:
        pr = [[col(c) for c in p if c != SA] for p in d["partners"]]
        has_loop = any(x.split(" (")[0] in LOOP for x in pr[0])
        loop_every &= has_loop
        L.append(f"  H4 fold {d['fold']}: partners of the supply-air temperature, level relation: {', '.join(pr[0]) or 'none'}; "
                 f"spread relation: {', '.join(pr[1]) or 'none'}")
    zb = np.concatenate([d["zmed"][use[k] & (d["kind"] == "bias")] for k, d in enumerate(D)])
    ze = np.concatenate([d["zmed"][use[k] & (d["kind"] == "equip")] for k, d in enumerate(D)])
    zh = np.concatenate([np.asarray(h[1])[np.asarray(h[3]) >= 12] for d in D for h in d["healthy"]])
    L.append("  H4: day median of |scaled error| (1 = the healthy 99% scale) of each sensor's level relation, median over days: bias / equipment / healthy left-out")
    for j in range(J):
        L.append(f"    {names[j]:12s} {np.nanmedian(zb[:, j]):.3f} / {np.nanmedian(ze[:, j]):.3f} / {np.nanmedian(zh[:, j]):.3f}")
    sa_b, sa_h = np.nanmedian(zb[:, SA]), np.nanmedian(zh[:, SA])
    other = max(np.nanmedian(zb[:, j]) for j in range(J) if j != SA)
    sh_b, sh_h = np.nanmean(zb[:, SA] > 1), np.nanmean(zh[:, SA] > 1)
    L.append(f"    supply-air temperature: days with median above 1: bias {sh_b:.3f}, healthy {sh_h:.3f}")
    h4 = loop_every and sa_b <= 1 and other > sa_b
    L.append(f"  H4 (written rule: a loop signal is a partner in every fold, and the bias-day error stays in the healthy range while other relations move more): "
             f"loop partner in every fold {'yes' if loop_every else 'no'}, bias-day median {sa_b:.3f}, largest other {other:.3f} -> {'YES' if h4 else 'no'}")
    # ---- H5: the limit
    rat = np.concatenate([d["peak_all"][use[k] & (d["kind"] == "bias"), SA] / d["limit"] for k, d in enumerate(D)])
    ratmax = np.concatenate([d["peak_all"][use[k] & (d["kind"] == "bias")].max(1) / d["limit"] for k, d in enumerate(D)])
    below = float(np.mean(rat < 1))
    lims = ", ".join(f"{d['limit']:.2f}" for d in D)
    L.append(f"  H5: bias days whose supply-air temperature score stays below the promised limit {below:.3f}; median score / limit {np.median(rat):.3f} "
             f"(largest sensor of the day: {np.median(ratmax):.3f}); promised limits per fold {lims}")
    top = [(m, kd) for d in D for (w, n, pk, m, kd, nw, sh, ch) in d["behind"] if pk >= d["limit"]]
    if top:
        ms = [t[0] for t in top]
        kd_ = [t[1] for t in top]
        L.append(f"    healthy left-out days at or above the limit: {len(top)}; sensor: " + ", ".join(f"{names[m]} {ms.count(m) / len(top):.2f}" for m in sorted(set(ms), key=ms.count, reverse=True)[:5])
                 + "; kind: " + ", ".join(f"{x} {kd_.count(x) / len(top):.2f}" for x in sorted(set(kd_), key=kd_.count, reverse=True)))
    L.append(f"  H5 (written rule: on most bias days the supply-air temperature's score stays below the promised limit): {below:.3f} -> {'YES' if below > 0.5 else 'no'}")
    K = [len(d["peaks"]) for d in D]
    L.append(f"    Added after the first tables: the promised limit is infinite because each fold has K = {', '.join(map(str, K))} training worlds; the two-layer "
             f"limit of T1 (caf/vouch.py) needs 1 / (K + 1) <= 0.10, so K >= 9. No method can blame at the promised limit on LBNL (E2's rows there say nothing)")
    # ---- readings in their own units
    lb = st["lbnl"]
    L.append("  Readings in their own units, mean over fan-on minutes (supply air minus its setpoint °F, cooling valve command, mixed air °F, zones °F):")
    for c in ["AHU"] + [x for x in lb if x.startswith("coi_bias")]:
        r = lb[c]
        L.append(f"    {c:16s} {r['sa_minus_spt']:+.2f}  {r['valve']:.3f}  {r['ma']:.2f}  {r['zone']:.2f}")
    eqc = [x for x in lb if x != "AHU" and not x.startswith("coi_bias")]
    L.append(f"    equipment cases: supply air minus setpoint {min(lb[x]['sa_minus_spt'] for x in eqc):+.2f} to {max(lb[x]['sa_minus_spt'] for x in eqc):+.2f}")
    # ---- B3, B4 (and VOUCH-3): is the supply-air temperature the sensor they point at?
    L.append("  Which sensor a method points at (largest per-day peak, days with any score above 0): share of days on which it is the supply-air temperature, bias / equipment")
    for q in ("B3", "B4", "B1", "B2"):
        bb, ee = [], []
        for k, d in enumerate(D):
            pk = base[q][k][2]
            a = pk.max(1) > 0
            top_ = pk.argmax(1) == SA
            bb.append(top_[use[k] & (d["kind"] == "bias") & a]), ee.append(top_[use[k] & (d["kind"] == "equip") & a])
        bb, ee = np.concatenate(bb), np.concatenate(ee)
        L.append(f"    {q:8s} {bb.mean() if len(bb) else np.nan:.3f} ({len(bb)} days) / {ee.mean() if len(ee) else np.nan:.3f} ({len(ee)} days)")
    bb = np.concatenate([(d["peak_all"].argmax(1) == SA)[use[k] & (d["kind"] == "bias") & (d["peak_all"].max(1) > 0)] for k, d in enumerate(D)])
    ee = np.concatenate([(d["peak_all"].argmax(1) == SA)[use[k] & (d["kind"] == "equip") & (d["peak_all"].max(1) > 0)] for k, d in enumerate(D)])
    L.append(f"    VOUCH-3  {bb.mean():.3f} ({len(bb)} days) / {ee.mean():.3f} ({len(ee)} days)")
    L.append("")
    return dict(h4=h4, h5=below)


def main():
    L = [__doc__.splitlines()[0], ""]
    hugadb(L)
    lbnl(L)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
