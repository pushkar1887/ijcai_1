"""E7 test (plan 10, written down on 2026-12-31 before any run): real changes that move one sensor, VOUCH-3 against the count rule B2.

(1) Blamed at one-sensor changes: the share of a set's one-sensor changes with a blame of any sensor in their horizon, per world, averaged over
    the worlds that have one, read where the method's measured false blame on all healthy runs equals the set's promise (its cuts ordered by
    false blame, linear between them, the fewest blamed at a tie). Delta1 = B2 minus VOUCH-3. From data/proc/e7/ (caf/exp/e7.py).
(2) Net right: E1's number (one broken sensor, medium and large, no stuck, at equal measured false blame = the promise; e1_test) from round
    5's VOUCH-3 ("V3 check", data/proc/dev2/<set>_r5_*) and the classic run's B2 (data/proc/e1/<set>_classic_*; PAMAP2 data/proc/dev2/).
    Delta2 = VOUCH-3 minus B2.
A set counts with at least 10 one-sensor changes; fields as in E1 (wearables weighted by their people). E7 passes if Delta1 >= 0 and
Delta2 >= 0, each the mean over the fields that count. Paired 95% intervals from 10,000 resamples of test worlds within each set (seed 0, the
sets drawn in the order of SETS, one draw per set for both numbers). Also shown: what plan 10's card lists.

--locked (E7L, plan 10, written down on 2026-12-31 before the run): the same on the locked sets Luo 2020, the hydraulic rig and VitalDB from
data/proc/e7l/ (caf/exp/e7l.py), at the promise 0.10; (2) from E1R-2's VOUCH-3 (data/proc/e1r2/<set>_vouch_0_*) and E1R's B2
(data/proc/e1r/<set>_classic_0_*); each field is one set; the repeat check against the same two files. Only the card's numbers, each over all
of a set's changes: no split of E1R's menu by fault kind (Pushkar's rule for these sets).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e7_test.py            -> caf/results/e7/e7.txt
                    .venv\\Scripts\\python -I caf\\exp\\e7_test.py --locked   -> caf/results/e7/e7l.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import dev2  # noqa: E402
import e1_test  # noqa: E402
import e7  # noqa: E402

OUT = ROOT / "caf" / "results" / "e7" / "e7.txt"
E1, PROC = ROOT / "data" / "proc" / "e1", ROOT / "data" / "proc"
SETS = e7.SETS
ALPHA = {"pamap2": .125, "dsads": .125, "realdisp": .10, "plant": .10, "vtac": .10}
FIELDS = {"wearables": ("pamap2", "dsads", "realdisp"), "plant": ("plant",), "icu": ("vtac",)}
NAME = {"pamap2": "PAMAP2", "dsads": "DSADS", "realdisp": "REALDISP", "plant": "multi-mode TEP", "vtac": "VTaC"}
LOOK = {"pamap2": ("misplaced", "replay"), "dsads": ("misplaced", "replay"), "realdisp": ("misplaced", "replay"), "plant": ("replay",), "vtac": ()}
LSETS = ("luo", "hydraulic", "vitaldb")
LFIELDS = {"wearables": ("luo",), "plant": ("hydraulic",), "icu": ("vitaldb",)}
LNAME = {"luo": "Luo 2020", "hydraulic": "hydraulic rig", "vitaldb": "VitalDB"}
MIN, NB = 10, 10000
B2K, B2O = ("B2", "one"), ("B2 count rule", "one")


def v3k(d):
    return ("V3", "one" if dev2.FIELD[d] == "icu" else "all")


def classic_dir(d):
    return dev2.KEEP if d == "pamap2" else E1


# ------------------------------------------------------------------------------------------------ loading
def stack7(R, icu):
    """E7's fold files joined: healthy runs, changes (their world and run among all healthy runs), one-sensor mask, false blame and codes."""
    off, world, cw, crun, moved, one = 0, [], [], [], [], []
    for r in R:
        w = np.asarray(r["world"])
        run = np.array([c["run"] for c in r["changes"]], int)
        ok = (np.array([c["present"].sum() >= 2 for c in r["changes"]], bool) if icu else np.ones(len(run), bool))
        world.append(w), cw.append(w[run]), crun.append(run + off), moved.append(r["moved"]), one.append((r["moved"].sum(1) == 1) & ok)
        off += len(w)
    o = dict(world=np.concatenate(world), cworld=np.concatenate(cw), crun=np.concatenate(crun), moved=np.concatenate(moved),
             one=np.concatenate(one))
    for x in ("false", "code"):
        o[x] = {q: np.concatenate([r[x][q] for r in R], 1) for q in R[0][x]}
    return o


def load(d):
    """(E7's outcomes, round 5's V3 outcomes, the classic run's B2 outcomes, missing E7 folds)."""
    f7 = [e7.KEEP / f"{a}_e7_{p}_{k}.pkl" for a, _, p, k in e7.jobs(d)]
    miss = [f.name for f in f7 if not f.exists()]
    if miss:
        return None, None, None, miss
    r5 = [dev2.KEEP / f"{a}_r5_{p}_{k}.pkl" for a, _, p, k in dev2.jobs(d, "r5")]
    cl = [classic_dir(d) / f"{a}_classic_{p}_{k}.pkl" for a, _, p, k in dev2.jobs(d, "classic")]
    o = stack7([pickle.loads(f.read_bytes()) for f in f7], dev2.FIELD[d] == "icu")
    v, c = (bench.stack([pickle.loads(f.read_bytes()) for f in fs]) for fs in (r5, cl))
    assert (v["meta"] == c["meta"]).all() and (v["fam"] == c["fam"]).all(), f"{d}: round 5 and the classic run have different cases"
    return o, v, c, []


def repeat(d):
    """Per fold: E7's V3 and B2 false-blame outcomes on the healthy runs (and the worlds) against round 5's and the classic run's."""
    eq, n = {"V3": 0, "B2": 0}, 0
    for a, _, p, k in e7.jobs(d):
        x = pickle.loads((e7.KEEP / f"{a}_e7_{p}_{k}.pkl").read_bytes())
        y = pickle.loads((dev2.KEEP / f"{a}_r5_{p}_{k}.pkl").read_bytes())
        z = pickle.loads((classic_dir(d) / f"{a}_classic_{p}_{k}.pkl").read_bytes())
        eq["V3"] += bool(np.array_equal(x["false"][v3k(d)], y["false"]["V3 check", v3k(d)[1]]) and np.array_equal(x["world"], y["world"]))
        eq["B2"] += bool(np.array_equal(x["false"][B2K], z["false"][B2O]) and np.array_equal(x["world"], z["world"]))
        n += 1
    return eq, n


def load_locked(d):
    """E7L: (E7L's outcomes, E1R-2's VOUCH-3 outcomes, E1R's B2 outcomes, missing folds, the repeat check per fold {"V3": equal, "B2": equal}, folds)."""
    import e1r
    import e7l
    n = e1r.FOLDS[d]
    f7 = [e7l.KEEP / f"{d}_e7l_0_{k}.pkl" for k in range(n)]
    miss = [f.name for f in f7 if not f.exists()]
    if miss:
        return None, None, None, miss, None, n
    u = "one" if e7l.FIELD[d] == "icu" else "all"
    R = [pickle.loads(f.read_bytes()) for f in f7]
    V = [pickle.loads((PROC / "e1r2" / f"{d}_vouch_0_{k}.pkl").read_bytes()) for k in range(n)]
    C = [pickle.loads((PROC / "e1r" / f"{d}_classic_0_{k}.pkl").read_bytes()) for k in range(n)]
    eq = {"V3": sum(bool(np.array_equal(r["false"]["V3", u], v["false"]["VOUCH", u]) and np.array_equal(r["world"], v["world"])) for r, v in zip(R, V)),
          "B2": sum(bool(np.array_equal(r["false"][B2K], c["false"][B2O]) and np.array_equal(r["world"], c["world"])) for r, c in zip(R, C))}
    o = stack7(R, e7l.FIELD[d] == "icu")
    v, c = bench.stack(V), bench.stack(C)
    assert (v["meta"] == c["meta"]).all() and (v["fam"] == c["fam"]).all(), f"{d}: E1R-2 and E1R have different cases"
    return o, v, c, [], eq, n


# ------------------------------------------------------------------------------------------------ number (1)
def table(o, q, sel, hit=lambda c: c > 0):
    """F (cuts, worlds): false blame per world; H (cuts, worlds): per world the share of the selected changes with hit(code), NaN where a
    world has none."""
    u = np.unique(o["world"])
    F = np.array([bench.by_world(f.astype(float), o["world"])[1] for f in o["false"][q]])
    H = np.full(F.shape, np.nan)
    if sel.any():
        for i in range(len(F)):
            w, v = bench.by_world(hit(o["code"][q][i, sel]).astype(float), o["cworld"][sel])
            H[i, np.searchsorted(u, w)] = v
    return F, H


def at_fb(F, H, idx, at):
    """The share where the measured false blame (mean over the drawn worlds) equals at: cuts ordered by false blame, (0, 0) first, linear
    between them, the fewest at a tie. NaN if no drawn world has a selected change."""
    fb = F[:, idx].mean(1)
    G = H[:, idx]
    n = np.isfinite(G).sum(1)
    if not n.any():
        return np.nan
    h = np.where(n > 0, np.nansum(G, 1) / np.maximum(n, 1), 0.0)
    k = np.argsort(fb, kind="stable")
    fb, h = np.r_[0.0, fb[k]], np.r_[0.0, h[k]]
    x = np.unique(fb)
    return float(np.interp(at, x, [h[fb == v].min() for v in x]))


def mean_h(H, i):
    v = H[i][np.isfinite(H[i])]
    return float(v.mean()) if len(v) else np.nan


def pi_of(o):
    """pi: per world the share of its healthy runs that hold a one-sensor change, averaged over worlds; and the worlds that have one."""
    u = np.unique(o["world"])
    has = np.zeros(len(o["world"]), bool)
    has[o["crun"][o["one"]]] = True
    return float(bench.by_world(has.astype(float), o["world"])[1].mean()), len(np.unique(o["cworld"][o["one"]])), len(u)


# ------------------------------------------------------------------------------------------------ the test
def main():
    L = [__doc__.splitlines()[0], ""]
    S = {}
    for d in SETS:
        o, v, c, miss = load(d)
        if o is None:
            L.append(f"{NAME[d]}: E7 folds missing ({len(miss)}): {', '.join(miss[:4])}{' ...' if len(miss) > 4 else ''}")
            continue
        S[d] = (o, v, c)
    if len(S) < len(SETS):
        L.append("E7: not every set has run yet")
        return finish(L)
    K = {d: dict(name=NAME[d], al=ALPHA[d], icu=dev2.FIELD[d] == "icu", q1=v3k(d), q2=("V3 check", v3k(d)[1]), look=LOOK[d]) for d in SETS}
    rep = ["== repeat check: E7's false blame on the healthy runs against round 5 (V3) and the classic run (B2), fold by fold =="]
    for d in S:
        eq, n = repeat(d)
        rep.append(f"  {NAME[d]}: V3 equal on {eq['V3']} of {n} folds, B2 equal on {eq['B2']} of {n}")
    judge(L, S, K, FIELDS, rep, "E7", "E1's menu", "wearables: PAMAP2, DSADS, REALDISP weighted by their people")
    return finish(L)


def locked():
    """E7L (plan 10, written down on 2026-12-31 before the run): E7 on the locked sets, at the promise 0.10; only the card's numbers."""
    global OUT
    OUT = OUT.with_name("e7l.txt")
    L = ["E7L test (plan 10, written down on 2026-12-31 before the run): E7 on the locked round-2 sets Luo 2020, the hydraulic rig and VitalDB, "
         "ninth use; VOUCH-3 against the count rule B2; every number over all of a set's changes", ""]
    S, rep = {}, ["== repeat check: E7L's false blame on the healthy runs against E1R-2 (V3) and E1R's classic run (B2), fold by fold =="]
    for d in LSETS:
        o, v, c, miss, eq, n = load_locked(d)
        if o is None:
            L.append(f"{LNAME[d]}: E7L folds missing ({len(miss)}): {', '.join(miss[:4])}{' ...' if len(miss) > 4 else ''}")
            continue
        S[d] = (o, v, c)
        rep.append(f"  {LNAME[d]}: V3 equal on {eq['V3']} of {n} folds, B2 equal on {eq['B2']} of {n}")
    if len(S) < len(LSETS):
        L.append("E7L: not every set has run yet")
        return finish(L)
    import e7l
    K = {d: dict(name=LNAME[d], al=.10, icu=e7l.FIELD[d] == "icu", q1=("V3", "one" if e7l.FIELD[d] == "icu" else "all"),
                 q2=("VOUCH", "one" if e7l.FIELD[d] == "icu" else "all"), look=()) for d in LSETS}
    judge(L, S, K, LFIELDS, rep, "E7L", "E1R's menu", "each field is one set")
    return finish(L)


def judge(L, S, K, FLD, rep, tag, menu, note):
    """The card's numbers for the sets S {set: (E7 outcomes, VOUCH-3's E1 outcomes, B2's E1 outcomes)}, appended to L. K per set: name, al (the
    promise), icu, q1 (V3's key in the E7 outcomes), q2 (V3's key in its E1 outcomes), look (fault kinds shown)."""
    L.append("== changes found (labels and raw numbers only; a sensor moves past the q quantile of comparable moments, q = 1 - 0.05/M) ==")
    count = {}
    for d, (o, v, c) in S.items():
        nm = o["moved"].sum(1)
        n1, (pi, nw, nu) = int(o["one"].sum()), pi_of(o)
        count[d] = n1
        L.append(f"  {K[d]['name']}: {len(nm)} changes; sensors moved 0: {int((nm == 0).sum())}, 1: {int((nm == 1).sum())}, 2: {int((nm == 2).sum())}, "
                 f"3 or more: {int((nm >= 3).sum())}; one-sensor changes {n1} in {nw} of {nu} worlds"
                 + ("" if not K[d]["icu"] else f" (at least two channels present)") + f" -> {'counts' if n1 >= MIN else 'does not count'}")
    L.append("")
    L += rep
    L.append("")

    # point values and per-world tables
    T = {}
    for d, (o, v, c) in S.items():
        al, one, q1 = K[d]["al"], o["one"], K[d]["q1"]
        t1 = {m: table(o, q, one) for m, q in (("V3", q1), ("B2", B2K))}
        tm = {m: table(o, q, one, lambda x: (x == 1) | (x == 2)) for m, q in (("V3", q1), ("B2", B2K))}
        t2s = {m: table(o, q, o["moved"].sum(1) >= 2) for m, q in (("V3", q1), ("B2", B2K))}
        sel = bench.select(v)
        t2 = {"V3": e1_test.per_world(v, K[d]["q2"], sel), "B2": e1_test.per_world(c, B2O, sel)}
        assert (np.unique(v["world"]) == np.unique(o["world"])).all(), f"{d}: other worlds in {tag} than in the E1 outcomes"
        T[d] = (t1, tm, t2s, t2, len(np.unique(o["world"])), al)

    def deltas(d, idx):
        t1, _, _, t2, _, al = T[d]
        d1 = at_fb(*t1["B2"], idx, al) - at_fb(*t1["V3"], idx, al)
        d2 = e1_test.at_equal(*t2["V3"], idx, al) - e1_test.at_equal(*t2["B2"], idx, al)
        return d1, d2

    use = [d for d in S if count[d] >= MIN]
    if not use:
        L.append(f"{tag}: no set has at least {MIN} one-sensor changes; not judged")
        return
    point = {d: deltas(d, np.arange(T[d][4])) for d in use}
    g, boot = np.random.default_rng(0), {d: [] for d in use}
    for _ in range(NB):
        for d in use:
            n = T[d][4]
            boot[d].append(deltas(d, g.integers(0, n, n)))
    boot = {d: np.array(b) for d, b in boot.items()}

    def field_val(vals):
        """{set: (d1, d2)} -> {field: (d1, d2)} over the fields that count; weighted by people."""
        out = {}
        for fld, ds in FLD.items():
            ds = [d for d in ds if d in use]
            if ds:
                w = np.array([T[d][4] for d in ds], float)
                out[fld] = tuple(float(np.average([vals[d][j] for d in ds], weights=w)) for j in (0, 1))
        return out

    pf = field_val(point)
    bf = [field_val({d: boot[d][b] for d in use}) for b in range(NB)]

    def ci(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return np.quantile(x, [.025, .975]), NB - len(x)

    L.append("== (1) blamed at one-sensor changes, at equal measured false blame = the promise; B2 minus V3 [95%] ==")
    for d in S:
        t1, tm, _, _, _, al = T[d]
        idx = np.arange(T[d][4])
        a, b = at_fb(*t1["V3"], idx, al), at_fb(*t1["B2"], idx, al)
        ma, mb = at_fb(*tm["V3"], idx, al), at_fb(*tm["B2"], idx, al)
        s = ""
        if d in use:
            (lo, hi), nan = ci(boot[d][:, 0])
            s = f"  B2 minus V3 {b - a:+.3f} [{lo:+.3f}, {hi:+.3f}]" + (f" ({nan} draws without a change left out)" if nan else "")
        L.append(f"  {K[d]['name']} ({al}): V3 {a:.3f}, B2 {b:.3f}{s}; the moved sensor itself named: V3 {ma:.3f}, B2 {mb:.3f}"
                 + ("" if d in use else "  (does not count)"))
    L.append("")
    L.append(f"== (2) net right on {menu} (one broken, medium and large, no stuck), at equal measured false blame = the promise; V3 minus B2 [95%] ==")
    for d in S:
        _, _, _, t2, n, al = T[d]
        idx = np.arange(n)
        a, b = e1_test.at_equal(*t2["V3"], idx, al), e1_test.at_equal(*t2["B2"], idx, al)
        s = ""
        if d in use:
            (lo, hi), _ = ci(boot[d][:, 1])
            s = f"  V3 minus B2 {a - b:+.3f} [{lo:+.3f}, {hi:+.3f}]"
        L.append(f"  {K[d]['name']} ({al}): V3 {a:.3f}, B2 {b:.3f}{s}" + ("" if d in use else "  (does not count)"))
    L.append("")
    L.append(f"== fields that count ({note}) ==")
    for fld, (x1, x2) in pf.items():
        (l1, h1), _ = ci([b.get(fld, (np.nan, np.nan))[0] for b in bf])
        (l2, h2), _ = ci([b.get(fld, (np.nan, np.nan))[1] for b in bf])
        L.append(f"  {fld}: Delta1 {x1:+.3f} [{l1:+.3f}, {h1:+.3f}], Delta2 {x2:+.3f} [{l2:+.3f}, {h2:+.3f}]")
    D1, D2 = (float(np.mean([v[j] for v in pf.values()])) for j in (0, 1))
    (l1, h1), n1 = ci([np.mean([v[0] for v in b.values()]) for b in bf])
    (l2, h2), _ = ci([np.mean([v[1] for v in b.values()]) for b in bf])
    L.append("")

    L.append("== shown, not judged ==")
    for d in S:
        o, v, c = S[d]
        t1, tm, t2s, t2, n, al = T[d]
        idx, a = np.arange(n), bench.ALPHAS.index(al)
        L.append(f"  {K[d]['name']}:")
        k2 = int((o["moved"].sum(1) >= 2).sum())
        L.append(f"    changes that move two or more sensors ({k2}), blamed at equal measured false blame: V3 {at_fb(*t2s['V3'], idx, al):.3f}, "
                 f"B2 {at_fb(*t2s['B2'], idx, al):.3f}")
        fb = {m: float(t1[m][0][a].mean()) for m in ("V3", "B2")}
        nr = {"V3": float(bench.net(v, K[d]["q2"], a, bench.select(v))[1].mean()), "B2": float(bench.net(c, B2O, a, bench.select(c))[1].mean())}
        L.append(f"    at the promised limit {al}: false blame V3 {fb['V3']:.3f}, B2 {fb['B2']:.3f}; blamed at one-sensor changes V3 {mean_h(t1['V3'][1], a):.3f}, "
                 f"B2 {mean_h(t1['B2'][1], a):.3f}; net right V3 {nr['V3']:.3f}, B2 {nr['B2']:.3f}")
        pi, nw, nu = pi_of(o)
        ceil = min(1.0, al / pi) if pi > 0 else 1.0
        look = []
        for kind in K[d]["look"]:
            s = bench.select(v, only=(kind,))
            if s.any():
                x = e1_test.at_equal(*e1_test.per_world(v, K[d]["q2"], s), idx, al)
                y = e1_test.at_equal(*e1_test.per_world(c, B2O, s), idx, al)
                look.append(f"{kind} V3 {x:.3f}, B2 {y:.3f}")
        L.append(f"    pi {pi:.3f} (worlds with a one-sensor change: {nw} of {nu}); T3's ceiling min(1, alpha/pi) {ceil:.3f}; "
                 f"shares blamed V3 {at_fb(*t1['V3'], idx, al):.3f}, B2 {at_fb(*t1['B2'], idx, al):.3f}"
                 + (f"; net right on E1's faults most like such a change: {'; '.join(look)}" if look else ""))
    L.append("")
    ok = D1 >= 0 and D2 >= 0
    L.append(f"{tag}: {'PASS' if ok else 'no pass'}, Delta1 {D1:+.3f} [{l1:+.3f}, {h1:+.3f}] and Delta2 {D2:+.3f} [{l2:+.3f}, {h2:+.3f}] over the "
             f"{len(pf)} fields that count ({', '.join(pf)}); sets that count: {', '.join(K[d]['name'] for d in use)}"
             + (f"; {n1} draws without a change left out of Delta1's interval" if n1 else ""))


def finish(L):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    locked() if "--locked" in sys.argv[1:] else main()
