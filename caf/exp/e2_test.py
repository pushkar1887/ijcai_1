"""E2 test (plan 10, written down before the run). Reads data/proc/e2/ only.

HuGaDB, per mixed recording (one to five gyroscopes listed as corrupted): RIGHT = at least one listed-corrupted unit named and no listed-healthy
unit named (cells the authors left empty count for neither); EXACT = the named units are exactly the listed ones. False blame = share of a
person's healthy recordings with any unit named. A world = a person.
LBNL, per day with at least 12 usable hours: RIGHT on a supply-air bias day = only the supply-air temperature named. False blame = share of days
of an equipment-fault case (a world) with any sensor named. Each bias case is scored by all three folds' models and averaged.
Both: the share right at measured false blame 0.10, as in E1; VOUCH (exact version) against the best of B1 to B7 (learned: mean of 3 seeds);
95% interval from 10,000 resamples (HuGaDB: people; LBNL: equipment cases and bias cases, each). E2 passes if both intervals are above 0
(one-sided p of E2 = the larger of the two). Also shown: the same at the promised limit, per unit, and HuGaDB's six-of-six recordings.
REALDISP: share of two-minute runs with any blame in self-placed and mutual recordings, against the person's ideal ones. No pass line.
VOUCH = VOUCH-3 (recipe.V3, freeze-3; plan 10, E2, written down on 2026-12-26 before any E2 run). VOUCH-2 (exact) is shown next to it and is
never the best baseline.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e2_test.py      -> caf/results/e2/e2.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402

KEEP, OUT, B, AT = ROOT / "data" / "proc" / "e2", ROOT / "caf" / "results" / "e2" / "e2.txt", 10000, 0.10
PROMISED = bench.ALPHAS.index(0.10)


def load(data):
    R = []
    for what in ("vouch", "vouch2", "classic", "learned"):
        R += [pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob(f"{data}_{what}_*.pkl"))]
    folds = sorted({r["world"] for r in R})
    out = {}
    for k in folds:
        rs = [r for r in R if r["world"] == k]
        base = rs[0]
        for r in rs[1:]:
            assert (r["kind"] == base["kind"]).all() and (r["name"] == base["name"]).all(), "different test runs"
        out[k] = dict(kind=base["kind"], label=base["label"], ok=base["ok"], name=base["name"], peak={q: v for r in rs for q, v in r["peak"].items()},
                      cuts={q: v for r in rs for q, v in r["cuts"].items()})
    return out


def groups(D):
    """{method: [keys]}: VOUCH exact ('all'), VOUCH-2 exact if it ran, each classic baseline, each learned baseline with its seeds."""
    keys = next(iter(D.values()))["peak"]
    g = {"VOUCH": [("VOUCH", "all")]} | ({"VOUCH-2": [("VOUCH-2", "all")]} if ("VOUCH-2", "all") in keys else {})
    for q in keys:
        if not q[0].startswith("VOUCH"):
            g.setdefault(q[0].rsplit(" s", 1)[0] if q[0][-3:-1] == " s" else q[0], []).append(q)
    return g


def named(d, q):
    """(cuts, runs, units) bool."""
    return d["peak"][q][None] > d["cuts"][q][:, None, None]


def hugadb(D, q):
    """F (cuts, people with healthy recordings), R and X (cuts, people): false blame, right, exact; and per-unit and six-of-six numbers."""
    F, R, X, extra = [], [], [], []
    for k, d in sorted(D.items()):
        n = named(d, q)
        h, m, six = d["kind"] == "healthy", d["kind"] == "mixed", d["kind"] == "all six"
        lab = d["label"]
        any_ = n.any(-1)
        if h.any():
            F.append(any_[:, h].mean(1))
        bad, good = lab == 1, lab == 0
        right = (n & bad).any(-1) & ~(n & good).any(-1)
        exact = ((n == bad) | (lab == -1)).all(-1)
        R.append(right[:, m].mean(1)), X.append(exact[:, m].mean(1))
        extra.append(dict(sens=(n & bad)[:, m].sum((1, 2)), nbad=bad[m].sum(), fpos=(n & good)[:, m].sum((1, 2)), ngood=good[m].sum(),
                          six_none=(~any_[:, six]).sum(1), nsix=six.sum()))
    return np.array(F).T, np.array(R).T, np.array(X).T, extra


def lbnl(D, q):
    """F (cuts, 12 equipment cases), R (cuts, 4 bias cases, mean over the folds)."""
    F, R = {}, {}
    for k, d in sorted(D.items()):
        n, use = named(d, q), d["ok"] >= 12
        for c in np.unique(d["world_id"]):
            s = use & (d["world_id"] == c)
            if c > 100:
                R.setdefault(c, []).append((n[:, s, 1] & ~np.delete(n[:, s], 1, -1).any(-1)).mean(1))
            else:
                F[c] = n[:, s].any(-1).mean(1)
    return np.array([F[c] for c in sorted(F)]).T, np.array([np.mean(R[c], 0) for c in sorted(R)]).T


def compare(name, stats, draw, L):
    """stats: {method: [(F, R) per seed]}; draw(g) -> (index into F's worlds, index into R's worlds)."""
    v = {m: np.mean([eq(F, R, None, None) for F, R in s]) for m, s in stats.items()}
    b = max((m for m in v if not m.startswith("VOUCH")), key=v.get)
    g, boot = np.random.default_rng(0), []
    for _ in range(B):
        i, j = draw(g)
        boot.append(np.mean([eq(F, R, i, j) for F, R in stats["VOUCH"]]) - np.mean([eq(F, R, i, j) for F, R in stats[b]]))
    lo, hi = np.quantile(boot, [.025, .975])
    p = float((np.sum(np.array(boot) <= 0) + 1) / (B + 1))
    L.append("  right at 0.10 measured false blame: " + "  ".join(f"{m.split()[0]} {x:.3f}" for m, x in v.items()))
    if "VOUCH-2" in v:
        L.append(f"  VOUCH-3 minus VOUCH-2 (shown, not tested): {v['VOUCH'] - v['VOUCH-2']:+.3f}")
    L.append(f"  {name}: VOUCH minus best baseline ({b.split()[0]}) {v['VOUCH'] - v[b]:+.3f} [{lo:+.3f}, {hi:+.3f}], one-sided p {p:.4f} -> {'PASS' if lo > 0 else 'no pass'}")
    return lo > 0, p


def eq(F, R, i, j):
    """Share right at measured false blame AT: false blame averaged over F's worlds i, right over R's worlds j (None = all)."""
    Fi = F if i is None else F[:, i]
    Rj = R if j is None else R[:, j]
    fb, nt = Fi.mean(1), Rj.mean(1)
    k = np.argsort(fb, kind="stable")
    fb, nt = np.r_[0.0, fb[k]], np.maximum.accumulate(np.r_[0.0, nt[k]])
    x = np.unique(fb)
    return float(np.interp(AT, x, [nt[fb == u].max() for u in x]))


def main():
    L, ok, P = [__doc__.splitlines()[0], ""], {}, {}
    D = load("hugadb")
    if D:
        G = groups(D)
        S = {m: [hugadb(D, q) for q in qs] for m, qs in G.items()}
        L.append(f"== HuGaDB: {len(D)} people with mixed recordings ==")
        for m, s in S.items():                                              # learned: mean of the 3 seeds, as in the test
            c = PROMISED
            v = np.mean([[F[c].mean(), R[c].mean(), X[c].mean(), sum(x["sens"][c] for x in e) / max(sum(x["nbad"] for x in e), 1),
                          sum(x["fpos"][c] for x in e) / max(sum(x["ngood"] for x in e), 1),
                          sum(x["six_none"][c] for x in e) / max(sum(x["nsix"] for x in e), 1)] for F, R, X, e in s], 0)
            L.append(f"  {m:36s} promised limit: false blame {v[0]:.3f}, right {v[1]:.3f}, exact {v[2]:.3f}; per unit: corrupted named {v[3]:.3f}, "
                     f"listed-healthy named {v[4]:.3f}; six-of-six recordings with nobody named {v[5]:.3f}")
        nF, nR = S["VOUCH"][0][0].shape[1], S["VOUCH"][0][1].shape[1]
        hf = [k for k, d in sorted(D.items()) if (d["kind"] == "healthy").any()]
        pos = {k: i for i, k in enumerate(hf)}

        def draw(g):
            j = g.integers(0, nR, nR)
            i = np.array([pos[sorted(D)[x]] for x in j if sorted(D)[x] in pos])
            return (i if len(i) else np.arange(nF)), j
        ok["HuGaDB"], P["HuGaDB"] = compare("HuGaDB", {m: [(F, R) for F, R, _, _ in s] for m, s in S.items()}, draw, L)
        L.append("")
    D = load("lbnl")
    if D:
        for d in D.values():
            d["world_id"] = d["name"].astype(int)
        G = groups(D)
        S = {m: [lbnl(D, q) for q in qs] for m, qs in G.items()}
        L.append(f"== LBNL: {S['VOUCH'][0][0].shape[1]} equipment-fault cases, {S['VOUCH'][0][1].shape[1]} supply-air bias cases ==")
        for m, s in S.items():                                              # learned: mean of the 3 seeds, as in the test
            v = np.mean([[F[PROMISED].mean(), R[PROMISED].mean()] for F, R in s], 0)
            L.append(f"  {m:36s} promised limit: false blame {v[0]:.3f}, right {v[1]:.3f}")
        nF, nR = S["VOUCH"][0][0].shape[1], S["VOUCH"][0][1].shape[1]
        ok["LBNL"], P["LBNL"] = compare("LBNL", {m: s for m, s in S.items()}, lambda g: (g.integers(0, nF, nF), g.integers(0, nR, nR)), L)
        L.append("")
    D = load("realdisp")
    if D:
        L.append(f"== REALDISP: {len(D)} people (no pass line) ==")
        for m, qs in groups(D).items():
            q = qs[0]
            r = {kd: [] for kd in ("ideal", "self", "mutual")}
            for d in D.values():
                n = named(d, q).any(-1)
                for kd in r:
                    s = d["kind"] == kd
                    if s.any():
                        r[kd].append(n[PROMISED, s].mean())
            L.append(f"  {m:36s} share of two-minute runs with a blame at the promised limit: ideal {np.mean(r['ideal']):.3f}, self-placed {np.mean(r['self']):.3f}, mutual {np.mean(r['mutual']):.3f}")
        L.append("")
    if len(ok) == 2:
        L.append(f"E2 main test: {'PASS' if all(ok.values()) else 'NO PASS'} (HuGaDB {'pass' if ok['HuGaDB'] else 'no'}, LBNL {'pass' if ok['LBNL'] else 'no'}); one-sided p {max(P.values()):.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
