"""Round 4, step 1 tables (plan 5.12): where VOUCH-2 loses its faults, stage by stage, and how other agreement rules would do. DEVELOPMENT
data only (the seven sets of plan 5.11); nothing here may enter the paper as a result, nothing here chooses a variant.

Every fold is first checked against sweep s1 ("I2+I3" = VOUCH-2): outcomes, placebo outcomes, delays and false blames must be equal bit for
bit, cuts to a relative 1e-9 (folds run on GitHub differ from this machine in the last bits of the cuts only).
Cases: the E1 selection (one broken sensor, large, stuck left out). Shares per world, then the mean over worlds. A fault is seen if one of
the alarms of caf/diag.py fires or VOUCH-2 blames any sensor in the fault's horizon; "unseen" also needs that no baseline sees it. Every
probe works at the promised false-blame rate, so their union is generous and "unseen" is a lower bound on what these data hide.
--v3 (plan 5.13, report 4): the same tables for VOUCH-3 (caf/exp/diag4.py --v3, files <data>_v3_<part>_<k>.pkl), every fold first checked
in the same way against "R4A copy" of sweep r4a (VOUCH-3 = recipe.V3). Exception, KERNEL below: on DSADS and REALDISP the copy search runs
on float32 dot products over a person's whole recording, and near ties between candidate stretches are settled by the CPU's BLAS kernel;
their r4a folds and their report-4 folds ran on different GitHub runners, and some folds are not bit-equal (found 2026-12-25 when this
check failed; the kernel test is in plan 5.13, report 4). There every fold must hold the same cases, and on r4a's cuts VOUCH-3's net right
at equal false blame and its false blame at the promised limit must equal r4a's to TOL; the differences are counted in the output.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\diag4_test.py [--v3] [--out FILE]
    -> caf/results/diag4/diag4.txt (--v3: diag4_v3.txt), or FILE
"""
import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import dev2  # noqa: E402
import dev2_test as d2  # noqa: E402
import diag4  # noqa: E402
import e1_test as t  # noqa: E402

DIAG, DEV, E1 = ROOT / "data" / "proc" / "diag4", ROOT / "data" / "proc" / "dev2", ROOT / "data" / "proc" / "e1"
OUT = ROOT / "caf" / "results" / "diag4" / "diag4.txt"
HEAD_V3 = ("Round 4, step 2, report 4 (plan 5.13): the tables of plan 5.12 for VOUCH-3 (recipe.V3 = VOUCH-2 plus the copy kind), where it loses",
           "its faults, stage by stage, and how other agreement rules would do. DEVELOPMENT data only (the seven sets of plan 5.11); nothing here",
           "may enter the paper as a result, nothing here chooses a variant.")
# per mode: the method's name in the tables, the sweep and variant every fold must reproduce, the header (None: this docstring's), the output
MODES = {False: dict(name="VOUCH-2", sweep="s1", variant="I2+I3", ref="sweep s1", head=None, out=OUT),
         True: dict(name="VOUCH-3", sweep="r4a", variant="R4A copy", ref="sweep r4a (R4A copy)", head=HEAD_V3, out=OUT.with_name("diag4_v3.txt"))}
SETS, ALPHA = diag4.SETS, d2.ALPHA
KERNEL, TOL = {"dsads", "realdisp"}, 5e-4                                   # --v3 only; TOL: half the last digit of plan 5.13's tables
GUARANTEE = {"all": "alpha (T1)", "peak": "alpha (T1)", "split": "alpha (split)", "plus": "2 alpha", "plus/2": "alpha",
             "one": "none", "but1": "none", "med": "none"}
STAGES = ("detect", "rank", "gate", "strength")
right = lambda c: (c == 1) | (c == 2)                                       # noqa: E731


def wmean(x, w):
    return float(bench.by_world(np.asarray(x, float), w)[1].mean()) if len(x) else np.nan


def load(data, v3=False):
    """Stacked diagnosis of all folds (job order), per-case fold index, per-fold cuts, number of folds checked against s1 (v3: r4a's
    "R4A copy"); None if incomplete."""
    m = MODES[v3]
    icu = dev2.FIELD[data] == "icu"
    meth, q = ("split", (m["variant"], "one")) if icu else ("all", (m["variant"], "all"))
    R, folds, missing, ref, mine, diff = [], [], [], [], [], []
    for _, p, k in diag4.jobs(data):
        f = diag4.path(data, p, k, v3)
        if not f.exists():
            missing.append(f.name)
            continue
        a, b = pickle.loads(f.read_bytes()), pickle.loads((DEV / f"{data}_{m['sweep']}_{p}_{k}.pkl").read_bytes())
        n = len(b["cuts"][q])
        cases = np.array_equal(a["meta"], b["meta"]) and (a["fam"] == b["fam"]).all()
        same = (cases and np.allclose(a["cuts"][meth][:n], b["cuts"][q], rtol=1e-9, atol=0)    # GitHub folds: the same up to the last bits
                and all(np.array_equal(a[x][meth][:n], b[x][q]) for x in ("code", "null", "delay", "false")))
        assert same or (v3 and data in KERNEL and cases), f"{f.name}: not the outcomes of {m['ref']}"
        if v3 and data in KERNEL:                                           # r4a's fold, and the same with this fold's outcomes on r4a's cuts
            A = {x: np.asarray(a[x][meth][:n]) for x in ("code", "null", "delay", "false")}
            diff.append((not same, int(sum((A["code"][i] != np.asarray(b["code"][q][i])).any() for i in range(n))), n,
                         int((A["code"] != np.asarray(b["code"][q])).sum()), A["code"].size))
            ref.append(b), mine.append({**b, **{x: {q: A[x]} for x in A}, "cuts": {q: np.asarray(a["cuts"][meth][:n])}})
        R.append(a), folds.append((p, k))
    if missing:
        return None, missing
    o = bench.stack(R)
    if diff:                                                                # KERNEL: the set-level numbers of plan 5.13 must not move
        s, al = bench.select(o, drop=("stuck",)), ALPHA[data]
        ia, x0, x1 = bench.ALPHAS.index(al), bench.stack(ref), bench.stack(mine)
        Wr, Wm = t.per_world(x0, q, s), t.per_world(x1, q, s)
        v = (t.at_equal(*Wr, np.arange(Wr[0].shape[1]), al), t.at_equal(*Wm, np.arange(Wm[0].shape[1]), al))
        fb = tuple(wmean(x["false"][q][ia], x["world"]) for x in (x0, x1))
        assert abs(v[1] - v[0]) <= TOL and abs(fb[1] - fb[0]) <= TOL, f"{data}: the kernel moves plan 5.13's numbers, {v}, {fb}"
        D = np.array(diff)
        o["kernel"] = dict(folds=int(D[:, 0].sum()), of=len(D), cuts=int(D[:, 1].sum()), cuts_of=int(D[:, 2].sum()), cells=int(D[:, 3].sum()),
                           cells_of=int(D[:, 4].sum()), v=v, fb=fb)
    o["hz"] = {x: np.concatenate([r["hz"][x] for r in R]) for x in R[0]["hz"]}
    o["fold"] = np.concatenate([np.full(len(r["meta"]), i) for i, r in enumerate(R)])
    o["cutsf"], o["K"], o["Ksplit"], o["folds"], o["meth"] = [r["cuts"] for r in R], [r["K"] for r in R], [r["Ksplit"] for r in R], folds, meth
    return o, []


def baselines(data, o):
    """{baseline: [(outcomes, key) per seed]} on the same cases, folds in job order."""
    whats = [(DEV, "classic")] if data in ("pamap2", "tep", "cinc") else [(E1, "classic"), (E1, "learned")]
    out = {}
    for folder, what in whats:
        R = []
        for p, k in o["folds"]:
            f = folder / f"{data}_{what}_{p}_{k}.pkl"
            if not f.exists():
                break
            R.append(pickle.loads(f.read_bytes()))
        if len(R) < len(o["folds"]):
            continue
        b = bench.stack(R)
        assert np.array_equal(b["meta"], o["meta"]) and (b["fam"] == o["fam"]).all(), f"{data} {what}: different cases"
        for q in b["code"]:
            out.setdefault(q[0].rsplit(" s", 1)[0] if q[0][-3:-1] == " s" else q[0], []).append((b, q))
    return out


def op(o, q, al, s):
    """Cut index at equal measured false blame: the largest pooled false blame not above the promise (ties: the larger net right)."""
    fb = np.array([wmean(f, o["world"]) for f in o["false"][q]])
    c = np.flatnonzero(fb <= al + 1e-12)
    c = c[fb[c] == fb[c].max()]
    if q not in o["code"]:
        return int(c[0]), fb
    return int(max(c, key=lambda i: bench.net(o, q, i, s)[1].mean())), fb


def op_union(o, al, a=("alarm", "alarm_contrast")):
    """One grid index for the union of the two alarms (both grids are the same quantiles of their own healthy peaks): the largest pooled
    false alarm of the union not above the promise."""
    fb = np.array([wmean(o["false"][a[0]][i] | o["false"][a[1]][i], o["world"]) for i in range(len(o["false"][a[0]]))])
    c = np.flatnonzero(fb <= al + 1e-12)
    return int(c[np.argmax(fb[c])]), fb


NCOARSE = len(bench.ALPHAS) + 18 + 6                                       # the cuts of bench.cut_grid, as in the sweeps and in E1


def coarse(o, q):
    """Outcomes of rule q on the cuts of bench.cut_grid only, so that E1's number is that of the sweeps (and of the baselines)."""
    return dict(o, code={q: o["code"][q][:NCOARSE]}, null={q: o["null"][q][:NCOARSE]}, false={q: o["false"][q][:NCOARSE]})


def thr(o, rule, i):
    return np.array([o["cutsf"][f][rule][i] for f in range(len(o["cutsf"]))])[o["fold"]]


def stages(o, al, s):
    """Per case booleans of the stages (plan 5.12) and the endpoints."""
    hz, meth, icu = o["hz"], o["meth"], o["meth"] == "split"
    one = "split" if icu else "one"
    iA, _ = op_union(o, al)
    i1, _ = op(o, one, al, s)
    iM, _ = op(o, meth, al, s)
    ia = bench.ALPHAS.index(al)
    ok = hz["ok"]
    De = ok & (hz["alarm"] > thr(o, "alarm", iA)[:, None])
    Dc = ok & (hz["alarm_contrast"] > thr(o, "alarm_contrast", iA)[:, None])
    V = o["code"][meth][iM] != 0                                            # VOUCH-2 blames somebody in the horizon (any sensor)
    D = De | Dc | V[:, None]
    iN, _ = op(o, "alarm_norm", al, s)
    Dn = (ok & (hz["alarm_norm"] > thr(o, "alarm_norm", iN)[:, None])).any(1)
    R = D & hz["point"]
    G = R & hz["gate"]
    St = G & (hz[f"s_{meth}"] > thr(o, meth, iM)[:, None])                  # the method's own score, at its equal-false-blame cut
    Li = G & (hz[f"s_{meth}"] > thr(o, meth, ia)[:, None])                  # the same at the promised limit
    eq, lim = right(o["code"][meth][iM]), right(o["code"][meth][ia])
    st = dict(detect=D.any(1), rank=R.any(1), gate=G.any(1), strength=St.any(1))
    st["right_eq"], st["right_lim"] = St.any(1) & eq, Li.any(1) & lim
    st["one_eq"] = right(o["code"][one][i1])                                 # agreement: one fit instead, at its own equal-false-blame cut
    st["one_lim"] = right(o["code"][one][ia])
    st["limit_ok"], st["detect_norm"], st["detect_energy"], st["detect_contrast"] = Li.any(1), Dn, De.any(1), Dc.any(1)
    st["detect_alarms"], st["detect_vouch"] = (De | Dc).any(1), V
    st["eq"], st["lim"] = eq, lim
    st["null_eq"], st["null_lim"] = right(o["null"][meth][iM]), right(o["null"][meth][ia])
    # why the ranking failed: the part with the largest alarm, at the most alarmed window of the horizon
    a = np.where(D, hz["alarm"] + hz["alarm_contrast"], -np.inf)
    w = hz["why"][np.arange(len(a)), a.argmax(1)]
    st["why"] = np.where(D.any(1), w, -1)
    return st, dict(alarm=iA, one=i1, meth=iM, limit=ia)


CAUSES = ("right", "unseen", "relations miss it", "wrong pattern", "ranking", "gate", "weak score", "conservative", "healthy named")


def causes(st, br, regime):
    """One first cause per fault case (plan 5.12); the shares add up to 1. regime "eq": equal false blame; "lim": the promised limit.
    unseen: the alarm does not see it and no baseline sees it either; relations miss it: some baseline sees it (br: per case, bool)."""
    ok, dec = (st["eq"], st["strength"]) if regime == "eq" else (st["lim"], st["limit_ok"])
    base = br if br is not None else np.zeros(len(ok), bool)
    wrong = np.isin(st["why"], (2, 3))
    c = np.select([ok, ~st["detect"] & ~base, ~st["detect"], ~st["rank"] & wrong, ~st["rank"], ~st["gate"], ~st["strength"], ~dec],
                  list(range(8)), 8)
    return c


def share(st, key, o, s):
    return wmean(st[key][s], o["meta"][s, 0])


def best_baseline(data, o, s, al):
    """Best baseline (E1's number) and, per baseline, which faults it sees at its own equal-false-blame cut: it names the broken sensor
    on the faulty run and not on the same run without the fault (a chance hit is not seeing), in at least half of its seeds."""
    B = baselines(data, o)
    if not B:
        return None, None, {}
    W = {k: [t.per_world(b, q, s) for b, q in v] for k, v in B.items()}
    n = W[next(iter(W))][0][0].shape[1]
    v = {k: t.value(W[k], np.arange(n), al) for k in W}
    b = max(v, key=v.get)
    sees = {}
    for k, L_ in B.items():
        x = []
        for bo, q in L_:
            i = op(bo, q, al, s)[0]
            x.append(right(bo["code"][q][i]) & ~right(bo["null"][q][i]))
        sees[k.split()[0]] = np.mean(x, 0) >= 0.5
    return (b, v[b]), sees[b.split()[0]], sees


def rule_table(o, s, al, L):
    W = {}
    for r in ("all", "peak", "but1", "med", "one", "plus", "split"):
        W[r] = t.per_world(o, r, s)
    n = W["all"][0].shape[1]
    ia = bench.ALPHAS.index(al)
    ih = len(bench.ALPHAS) + 24 + ia                                        # plus at alpha / 2 (diag.plus_grid)
    L.append(f"   rules on the same fits (net right at equal false blame on the finer grid of cuts, the same for every rule):")
    L.append(f"   {'rule':8s} {'promise':>14s} {'net right, equal FB':>20s} | at the limit: {'false':>6s} {'net':>6s}")
    for r in W:
        v = t.at_equal(*W[r], np.arange(n), al)
        fb, nr = wmean(o["false"][r][ia], o["world"]), bench.net(o, r, ia, s)[1].mean()
        L.append(f"   {r:8s} {GUARANTEE[r]:>14s} {v:20.3f} | {'':14s}{fb:6.3f} {nr:6.3f}")
    fb, nr = wmean(o["false"]["plus"][ih], o["world"]), bench.net(o, "plus", ih, s)[1].mean()
    L.append(f"   {'plus/2':8s} {GUARANTEE['plus/2']:>14s} {'':>20s} | {'':14s}{fb:6.3f} {nr:6.3f}")
    c = np.array([cf[o["meth"]][ia] for cf in o["cutsf"]])
    mx = np.array([cf[o["meth"]][21] for cf in o["cutsf"]])                 # quantile 1.0 of the healthy peaks (diag.grid)
    L.append(f"   the promised limit is the largest healthy peak in {int((c >= mx).sum())} of {len(c)} folds "
             f"(K = {min(o['K'])} to {max(o['K'])} left-out fits; split calibrates on {min(o['Ksplit'])} to {max(o['Ksplit'])} worlds)")


def main(v3=False, out=None):
    mode = MODES[v3]                                                        # (main already uses the names m and nm for other things)
    who, out = mode["name"], Path(out) if out else mode["out"]
    L = list(mode["head"] or __doc__.splitlines()[:2]) + [""]
    pooled = {}
    for data in SETS:
        o, missing = load(data, v3)
        if o is None:
            L.append(f"== {data}: not complete, missing {len(missing)} folds ({', '.join(missing[:3])}...)")
            L.append("")
            continue
        al, s = ALPHA[data], bench.select(o)
        icu = o["meth"] == "split"
        st, ix = stages(o, al, s)
        wd = o["meta"][s, 0]
        sh = {k: share(st, k, o, s) for k in STAGES + ("right_eq", "right_lim", "eq", "lim", "null_eq", "null_lim", "limit_ok", "detect_norm",
                                                       "one_eq", "one_lim",
                                                       "detect_energy", "detect_contrast", "detect_alarms", "detect_vouch")}
        bb, br, sees = best_baseline(data, o, s, al)
        anyb = np.any(list(sees.values()), 0) if sees else None
        Wm = t.per_world(coarse(o, o["meth"]), o["meth"], s)
        e1v = t.at_equal(*Wm, np.arange(Wm[0].shape[1]), al)
        Wf = t.per_world(o, o["meth"], s)
        e1f = t.at_equal(*Wf, np.arange(Wf[0].shape[1]), al)
        kr = o.get("kernel")
        bad = bool(kr and kr["folds"])
        L.append(f"== {data} ({dev2.FIELD[data]}): {s.sum()} fault cases, {len(np.unique(wd))} unseen worlds, {len(o['folds'])} folds, "
                 + ("the same cases as" if bad else "all equal to") + f" {mode['ref']}; promise {al}; rule {o['meth']}")
        if bad:
            L.append(f"   [FLAG] BLAS kernel (another GitHub runner): {kr['folds']} of {kr['of']} folds not bit-equal to {mode['ref']}; on its cuts "
                     f"{kr['cuts']} of {kr['cuts_of']} fold cuts and {kr['cells']} of {kr['cells_of']} case outcomes differ; net right at equal "
                     f"false blame {kr['v'][0]:.4f} there, {kr['v'][1]:.4f} here; false blame at the limit {kr['fb'][0]:.4f}, {kr['fb'][1]:.4f}")
        L.append(f"   {who} net right at equal false blame (E1's number, the sweeps' cuts) {e1v:.3f}; with the finer grid of cuts {e1f:.3f}"
                 + (f"; best baseline {bb[0]} {bb[1]:.3f}" if bb else ""))
        prev, row = 1.0, []
        for k in STAGES:
            row.append(f"{k} {sh[k]:.3f} (-{prev - sh[k] + 0.0:.3f})")
            prev = sh[k]
        L.append("   stages, share of faults still on track (lost at this stage): " + ", ".join(row))
        L.append(f"   detection {sh['detect']:.3f} = the alarms {sh['detect_alarms']:.3f} (explained length {sh['detect_energy']:.3f}, one sensor stands "
                 f"out {sh['detect_contrast']:.3f}) or {who} blames any sensor {sh['detect_vouch']:.3f}")
        L.append(f"   "
                 f"(whole length, not used: {sh['detect_norm']:.3f}); right but not detected: {wmean((st['eq'] & ~st['detect'])[s], wd):.3f} "
                 f"(whole length alone would miss {wmean((st['eq'] & ~st['detect_norm'])[s], wd):.3f})")
        L.append(f"   equal false blame: right {sh['right_eq']:.3f} (attribution -{sh['strength'] - sh['right_eq']:.3f}); actual right {sh['eq']:.3f}, "
                 f"bypass {sh['eq'] - sh['right_eq']:+.3f}; placebo {sh['null_eq']:.3f}")
        if not icu:
            L.append(f"   agreement (every left-out fit against one fit on all worlds, each at its own cut): right at equal false blame "
                     f"{sh['eq']:.3f} against {sh['one_eq']:.3f} ({sh['eq'] - sh['one_eq']:+.3f}); at the promised limit {sh['lim']:.3f} against "
                     f"{sh['one_lim']:.3f} ({sh['lim'] - sh['one_lim']:+.3f})")
        L.append(f"   promised limit: passes {sh['limit_ok']:.3f} (calibration {sh['limit_ok'] - sh['strength']:+.3f} against equal false blame), "
                 f"right {sh['right_lim']:.3f}; actual right {sh['lim']:.3f}; placebo {sh['null_lim']:.3f}")
        lost = {"detect": st["detect"] == 0, "rank": st["detect"] & ~st["rank"], "gate": st["rank"] & ~st["gate"],
                "strength": st["gate"] & ~st["strength"]}
        if br is not None:
            L.append(f"   faults {who} loses at each stage that the best baseline sees / that some baseline sees: " + ", ".join(
                f"{k} {wmean(br[s & v], o['meta'][s & v, 0]):.2f} / {wmean(anyb[s & v], o['meta'][s & v, 0]):.2f} (n {int((s & v).sum())})"
                for k, v in lost.items() if (s & v).sum()))
            q = s & lost["detect"]
            L.append("   of the faults the alarm does not see, each baseline sees: " + ", ".join(
                f"{k} {wmean(x[q], o['meta'][q, 0]):.2f}" for k, x in sees.items()) + f" (baselines: {', '.join(sees)})")
        wr = st["why"][s & lost["rank"]]
        if len(wr):
            L.append("   ranking losses, the most alarmed part: " + ", ".join(
                f"{nm} {np.mean(wr == i):.2f}" for i, nm in ((0, "points right but outvoted"), (1, "overlap (fits, another fits better)"),
                                                               (2, "wrong pattern (does not fit)"), (3, "may not blame it"))))
        first = np.full(len(s), -1)
        for k in STAGES[::-1]:
            first = np.where(~st[k], STAGES.index(k), first)
        by = s & st["eq"] & ~st["right_eq"]
        if by.sum():
            L.append("   bypass cases (right in the end, an earlier stage failed), by first failed stage: " + ", ".join(
                f"{k} {np.mean(first[by] == i):.2f}" for i, k in enumerate(STAGES)))
        cz = {r: causes(st, anyb, r) for r in ("eq", "lim")}
        for r, nm in (("eq", "equal false blame"), ("lim", "promised limit")):
            L.append(f"   first cause, {nm}: " + ", ".join(f"{c} {wmean(cz[r][s] == i, wd):.3f}" for i, c in enumerate(CAUSES)))
        L.append("   per fault kind, first cause at equal false blame (" + " / ".join(CAUSES) + "), then right at the limit; best baseline sees; some baseline sees; right with one fit at equal false blame:")
        for fam in sorted(set(o["fam"][s])):
            q = s & (o["fam"] == fam)
            if q.sum() < 20:
                continue
            v = [wmean(cz["eq"][q] == i, o["meta"][q, 0]) for i in range(len(CAUSES))]
            bt = f"  {wmean(br[q], o['meta'][q, 0]):.2f}  {wmean(anyb[q], o['meta'][q, 0]):.2f}" if br is not None else ""
            ag = "" if icu else f"  one fit {share(st, 'one_eq', o, q):.2f}"
            L.append(f"     {fam:20s} n {int(q.sum()):5d}  " + " ".join(f"{x:.2f}" for x in v) + f"  | {share(st, 'lim', o, q):.2f}{bt}{ag}")
        rule_table(o, s, al, L)
        pooled[data] = (sh, {r: [wmean(cz[r][s] == i, wd) for i in range(len(CAUSES))] for r in cz})
        L.append("")
    if pooled:
        L += ["== Where the faults go, per field (mean over its sets, every set the same weight)", ""]
        for f in ("wearables", "plant", "icu"):
            ds = [d for d in pooled if dev2.FIELD[d] == f]
            if not ds:
                continue
            m = lambda k: np.mean([pooled[d][0][k] for d in ds])            # noqa: E731
            prev, row = 1.0, []
            for k in STAGES:
                row.append(f"{k} -{prev - m(k):.3f}")
                prev = m(k)
            L.append(f"   {f:9s} ({', '.join(ds)}): " + ", ".join(row) + f", attribution -{m('strength') - m('right_eq'):.3f}; right {m('eq'):.3f} "
                     f"(one fit {m('one_eq'):.3f}); at the limit: calibration {m('limit_ok') - m('strength'):+.3f}, right {m('lim'):.3f} "
                     f"(one fit {m('one_lim'):.3f})")
            for r, nm in (("eq", "equal false blame"), ("lim", "promised limit")):
                v = np.mean([pooled[d][1][r] for d in ds], 0)
                L.append(f"   {'':9s} first cause, {nm}: " + ", ".join(f"{c} {x:.3f}" for c, x in zip(CAUSES, v)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", action="store_true", help="VOUCH-3: the files of diag4.py --v3, checked against r4a's R4A copy")
    ap.add_argument("--out", default="", help="write the tables here instead (default caf/results/diag4/diag4.txt, --v3: diag4_v3.txt)")
    ar = ap.parse_args()
    main(ar.v3, ar.out or None)
