"""Round 5, E3 line (plan 5.14, written down on 2026-12-29 before any code or sweep). Reads data/proc/e3r5/ (development data only).

Per detector X (B3 PCA, B4 regression, B5 autoencoder, B6 GDN) and development set d, net right at equal measured false blame = the promise
(E3's cases: one broken sensor, medium and large faults, stuck left out) of: X alone (world-wise limit), VOUCH around X, VOUCH around X +
checks, VOUCH around X + checks + copy; and of the controls without a detector (checks alone, checks + copy alone).
G(A, X, d) = arm A minus VOUCH around X. An arm A is kept as E3's wrapper if (i) the mean over the four detectors of the mean of G over each
detector's sets is at least +0.010; (ii) no detector's mean G is below -0.020; (iii) at the promised limit its measured false blame is not
above the promise beyond its 95% interval (10,000 resamples of worlds) on any set; (iv) for at least 3 of the 4 detectors, A minus its control
(averaged over the detector's sets) is above 0; (v) (i) without replay faults is at least 0. If both arms pass, the larger mean in (i); within
0.005, the simpler (+ checks). Also: E3's own test (plan 10, E3) on E1's four sets with the boundary fix of step 0a (B5 and B6 on the plant).

Before anything is judged: every set has all its folds; its cases are E1's (round 2's on PAMAP2, TEP, CinC); on E1's sets the arms of E3
("alone", "VOUCH around") repeat E3's files exactly, except B5 and B6 around the detector on the plant (step 0a).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e3_r5_test.py      -> caf/results/e3/e3_r5.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1_test as t  # noqa: E402

KEEP, E3DIR, E1DIR, DEV = (ROOT / "data" / "proc" / x for x in ("e3r5", "e3", "e1", "dev2"))
OUT = ROOT / "caf" / "results" / "e3" / "e3_r5.txt"
SETS = ("dsads", "realdisp", "vtac", "plant", "pamap2", "tep", "cinc")
E1SETS, E0SETS = ("dsads", "realdisp", "vtac", "plant"), ("pamap2", "tep", "cinc")
NAME = {"dsads": "DSADS", "realdisp": "REALDISP", "vtac": "VTaC", "plant": "multi-mode TEP", "pamap2": "PAMAP2", "tep": "TEP", "cinc": "CinC"}
ALPHA = {"dsads": 0.125, "realdisp": 0.10, "vtac": 0.10, "plant": 0.10, "pamap2": 0.125, "tep": 0.125, "cinc": 0.125}
SPLIT = ("vtac", "cinc")
FOLDS = {"dsads": 8, "realdisp": 17, "vtac": 1, "plant": 25, "pamap2": 8, "tep": 5, "cinc": 5}
DETS = {"pca": "B3 PCA", "reg": "B4 regression", "ae": "B5 autoencoder", "gdn": "B6 GDN"}
LEARNED = ("ae", "gdn")
ARMS = (("checks", "+ checks"), ("checks + copy", "+ checks + copy"))
B, GAIN, LOSS, TIE = 10000, 0.010, -0.020, 0.005
# Added after the run (plan 5.14, round 5 card): on GitHub one job per fold lands on any runner, and runners differ in their BLAS kernel
# (plan 5.13, report 4; plan 15, row 26). Where E3's arms are not repeated bit for bit on a set that ran on GitHub both times, the check is,
# as in plan 5.13: the same cases, and net right at equal false blame and false blame at the promised limit within 5e-4; it prints both.
GITHUB, MACHINE_TOL = ("dsads", "realdisp", "plant"), 5e-4


def stack(data, what):
    fs = sorted(KEEP.glob(f"{data}_{what}_*_*.pkl"))
    return (bench.stack([pickle.loads(p.read_bytes()) for p in fs]), [p.name for p in fs]) if fs else (None, [])


def machine_check(d, what, qs, L):
    """E3's files against round 5's for the arms qs (stacked over the folds): the two rule numbers. True if both within MACHINE_TOL."""
    fs = sorted(KEEP.glob(f"{d}_{what}_*_*.pkl"))
    A = bench.stack([pickle.loads((E3DIR / p.name).read_bytes()) for p in fs])
    R = bench.stack([pickle.loads(p.read_bytes()) for p in fs])
    al = ALPHA[d]
    i, s, n = bench.ALPHAS.index(al), bench.select(A), len(np.unique(A["world"]))
    ok = True
    for q in sorted(qs):
        va, vr = (t.at_equal(*t.per_world(o, q, s), np.arange(n), al) for o in (A, R))
        fa, fr = (bench.by_world(o["false"][q][i].astype(float), o["world"])[1].mean() for o in (A, R))
        k = int((A["code"][q] != R["code"][q]).sum())
        ok &= abs(vr - va) <= MACHINE_TOL and abs(fr - fa) <= MACHINE_TOL
        L.append(f"    [FLAG] {q[0]}: not bit for bit ({k} of {A['code'][q].size} case outcomes over all cuts); net right at equal false blame "
                 f"E3 {va:.5f}, round 5 {vr:.5f} ({vr - va:+.5f}); false blame at the limit {fa:.5f} / {fr:.5f}")
    return ok


def plant_edge(o_list):
    """Per case of the stacked plant files: True for a large single fault on one of the 7 boundary sensors (xmeas 1, 2, 3, 4, 19, 21, 22).
    A fold's cases come as 2 repeats x 41 sensors of large single faults first, every batch the same number of runs (bench_fresh._make);
    checked here, so the broken sensor of row r is (r // runs) % 41. Other cases: False."""
    from caf.bench_fresh import EDGE, J
    out = []
    for o in o_list:
        m = o["meta"]
        s = (m[:, 2] == 1) & (m[:, 3] == 1)
        idx = np.flatnonzero(s)
        nb = 1 + int((np.diff(m[idx, 1]) <= 0).sum())
        assert idx[0] == 0 and (idx == np.arange(len(idx))).all() and len(idx) % (2 * J) == 0 and nb == 2 * J, "plant case layout"
        e = np.zeros(len(m), bool)
        e[idx] = np.isin((idx // (len(idx) // (2 * J))) % J, EDGE)
        out.append(e)
    return np.concatenate(out)


def checks(L):
    """Every fold present, E1's (round 2's) cases, and E3's arms repeated; returns {set: {what: stacked}} of the complete sets."""
    out = {}
    for d in SETS:
        O = {}
        for what in ("linear", "learned"):
            if what == "learned" and d in SPLIT:
                continue
            o, names = stack(d, what)
            if len(names) != FOLDS[d]:
                L.append(f"  {NAME[d]} {what}: {len(names)} of {FOLDS[d]} folds; not judged yet")
                continue
            bad, arm, nfold = [], set(), set()
            for nm in names:
                r = pickle.loads((KEEP / nm).read_bytes())
                part = nm.split("_", 2)[2]
                ref = (E1DIR / f"{d}_vouch_{part}") if d in E1SETS else (DEV / f"{d}_r4a_{part}")
                c = pickle.loads(ref.read_bytes())
                if not (np.array_equal(c["meta"], r["meta"]) and list(c["fam"]) == list(r["fam"]) and np.array_equal(c["world"], r["world"])):
                    bad.append(f"{nm}: cases")
                e3 = E3DIR / nm
                if e3.exists():
                    old = pickle.loads(e3.read_bytes())
                    for q in old["code"]:
                        same = all(np.array_equal(old[k][q], r[k][q]) for k in ("code", "null", "false"))
                        fixed = d == "plant" and what == "learned" and q[0].startswith("VOUCH around")
                        if not same and not fixed:
                            arm.add(q)
                            nfold.add(nm)
                elif d in E1SETS:
                    bad.append(f"{nm}: E3's file missing")
            if arm and not bad and d in GITHUB and what == "linear":
                L.append(f"  {NAME[d]} {what}: E3's arms not bit for bit on {len(nfold)} of {len(names)} folds (both runs on GitHub; plan 5.13's check):")
                if not machine_check(d, what, arm, L):
                    bad.append(f"{sorted(q[0] for q in arm)} beyond {MACHINE_TOL}")
            elif arm:
                bad += [f"{q[0]} ({len(nfold)} folds)" for q in sorted(arm)]
            if bad:
                L.append(f"  {NAME[d]} {what}: STOP, " + "; ".join(bad[:6]))
                continue
            O[what] = o
            L.append(f"  {NAME[d]} {what}: {len(names)} folds, cases as {'E1' if d in E1SETS else 'round 2'}" + ((", E3's arms repeated" + (f" (within {MACHINE_TOL} on {len(nfold)} folds, [FLAG] above)" if arm else "")) if d in E1SETS else ""))
        if O and ("linear" in O) and (d in SPLIT or "learned" in O or not any(stack(d, "learned")[1])):
            if "learned" in O:
                assert np.array_equal(O["linear"]["meta"], O["learned"]["meta"]), d
            out[d] = O
    return out


def arms(O, d, drop=("stuck",)):
    """{(arm, X): (per_world F, N)} on set d; X None for the controls."""
    lin = O["linear"]
    s = bench.select(lin, drop=drop)
    u = "one" if d in SPLIT else "all"
    W = {}
    for nm, _ in ARMS:
        W[f"{nm} alone", None] = t.per_world(lin, (f"{nm} alone", u), s)
    for what, o in O.items():
        for x in DETS:
            if (f"{x} alone", "lim") not in o["code"]:
                continue
            W["alone", x] = t.per_world(o, (f"{x} alone", "lim"), s)
            W["around", x] = t.per_world(o, (f"VOUCH around {x}", u), s)
            for nm, _ in ARMS:
                W[nm, x] = t.per_world(o, (f"VOUCH around {x} + {nm}", u), s)
    return W


def fb_limit(o, q, al):
    a = bench.ALPHAS.index(al)
    return bench.ci(bench.by_world(o["false"][q][a].astype(float), o["world"])[1])


def edge_report(S, L):
    """Reported (plan 5.14): on the plant, large single faults of the 7 boundary sensors against the others, net right at the promised limit;
    B5 and B6 around the detector also from E3's own files, before step 0a."""
    if "plant" not in S:
        return
    fs = sorted(KEEP.glob("plant_linear_*_*.pkl"))
    e = plant_edge([pickle.loads(p.read_bytes()) for p in fs])
    al = ALPHA["plant"]
    i = bench.ALPHAS.index(al)
    L += ["", f"== multi-mode TEP, faults of the 7 boundary sensors (large, one sensor, stuck left out): net right at the promised limit {al}, "
          "boundary sensors | the other 34 =="]
    for x, lab in DETS.items():
        o = next((o for o in S["plant"].values() if (f"{x} alone", "lim") in o["code"]), None)
        if o is None:
            continue
        s = bench.select(o)
        row = f"  {lab:15s}"
        qs = [((f"{x} alone", "lim"), "alone"), ((f"VOUCH around {x}", "all"), "around")] + [((f"VOUCH around {x} + {nm}", "all"), sh) for nm, sh in ARMS]
        for q, sh in qs:
            row += f" | {sh} {bench.net(o, q, i, s & e)[1].mean():.3f} | {bench.net(o, q, i, s & ~e)[1].mean():.3f}"
        L.append(row)
        if x in LEARNED:
            old = bench.stack([pickle.loads((E3DIR / p.name.replace("_linear_", "_learned_")).read_bytes()) for p in fs])
            q = (f"VOUCH around {x}", "all")
            L.append(f"  {'':15s}   E3's file, before step 0a: around {bench.net(old, q, i, s & e)[1].mean():.3f} | {bench.net(old, q, i, s & ~e)[1].mean():.3f}")


def per_kind(S, L):
    """Reported (plan 5.14): net right at equal false blame = the promise per fault kind and set."""
    L += ["", "== Per fault kind (reported): net right at equal false blame = the promise; controls: checks alone / checks + copy alone; "
          "per detector: around / + checks / + checks + copy =="]
    for d, O in S.items():
        al, u, lin = ALPHA[d], "one" if d in SPLIT else "all", O["linear"]
        every = np.arange(len(np.unique(lin["world"])))
        xs = [x for x in DETS if any((f"{x} alone", "lim") in o["code"] for o in O.values())]
        L.append(f"  {NAME[d]}: controls | " + " | ".join(DETS[x].split()[0] for x in xs))
        for f in sorted(set(lin["fam"]) - {"stuck"}):
            s = bench.select(lin, only=(f,))
            if not s.any():
                continue
            v = lambda o, q: t.at_equal(*t.per_world(o, q, s), every, al)            # noqa: E731
            row = f"    {f:16s} " + " / ".join(f"{v(lin, (f'{nm} alone', u)):.3f}" for nm, _ in ARMS)
            for x in xs:
                o = next(o for o in O.values() if (f"{x} alone", "lim") in o["code"])
                row += " | " + " / ".join(f"{v(o, q):.3f}" for q in [(f"VOUCH around {x}", u)] + [(f"VOUCH around {x} + {nm}", u) for nm, _ in ARMS])
            L.append(row)


def main():
    L = [__doc__.splitlines()[0], "", "Checks before anything is judged:"]
    S = checks(L)
    L.append("")
    g = np.random.default_rng(0)
    V, Vn, FB, NR = {}, {}, {}, {}
    for d, O in S.items():
        al = ALPHA[d]
        W, Wn = arms(O, d), arms(O, d, ("stuck", "replay"))
        n = len(np.unique(O["linear"]["world"]))
        every = np.arange(n)
        V[d] = {k: t.at_equal(*w, every, al) for k, w in W.items()}
        Vn[d] = {k: t.at_equal(*w, every, al) for k, w in Wn.items()}
        u = "one" if d in SPLIT else "all"
        L.append(f"== {NAME[d]}: promise {al}, {n} unseen worlds; net right at equal false blame (without replay) | false blame at the promised limit [95%] ==")
        L.append(f"  controls: checks alone {V[d]['checks alone', None]:.3f} ({Vn[d]['checks alone', None]:.3f}), "
                 f"checks + copy alone {V[d]['checks + copy alone', None]:.3f} ({Vn[d]['checks + copy alone', None]:.3f})")
        for x, lab in DETS.items():
            if ("around", x) not in V[d]:
                continue
            o = next(o for o in O.values() if (f"{x} alone", "lim") in o["code"])
            row = f"  {lab:15s} alone {V[d]['alone', x]:.3f} | around {V[d]['around', x]:.3f} ({Vn[d]['around', x]:.3f})"
            for nm, sh in ARMS:
                q = (f"VOUCH around {x} + {nm}", u)
                FB[nm, x, d] = fb_limit(o, q, al)
                NR[nm, x, d] = bench.net(o, q, bench.ALPHAS.index(al), bench.select(o))[1].mean()
                row += (f" | {sh} {V[d][nm, x]:.3f} ({Vn[d][nm, x]:.3f}), G {V[d][nm, x] - V[d]['around', x]:+.3f}, "
                        f"limit fb {FB[nm, x, d][0]:.3f} [{FB[nm, x, d][1]:.3f}, {FB[nm, x, d][2]:.3f}] nr {NR[nm, x, d]:.3f}")
            L.append(row)
        L.append("")

    L.append("== Rule, per arm ==")
    if set(S) != set(SETS):
        L.append(f"  not judged: sets {[NAME[d] for d in SETS if d not in S]} are not complete")
    passed = {}
    for nm, sh in ARMS:
        mx, mxn, mc = {}, {}, {}
        for x in DETS:
            ds = [d for d in S if (nm, x) in V[d]]
            if not ds:
                continue
            mx[x] = np.mean([V[d][nm, x] - V[d]["around", x] for d in ds])
            mxn[x] = np.mean([Vn[d][nm, x] - Vn[d]["around", x] for d in ds])
            mc[x] = np.mean([V[d][nm, x] - V[d][f"{nm} alone", None] for d in ds])
        if len(mx) < 4:
            L.append(f"  {sh}: only {len(mx)} detectors so far")
            continue
        i, ii = float(np.mean(list(mx.values()))), min(mx.values())
        iii = all(FB[nm, x, d][1] <= ALPHA[d] + 1e-12 for (a, x, d) in FB if a == nm)
        iv = sum(v > 0 for v in mc.values())
        v_ = float(np.mean(list(mxn.values())))
        ok = i >= GAIN and ii >= LOSS and iii and iv >= 3 and v_ >= 0
        passed[nm] = (ok, i)
        L.append(f"  {sh}: (i) mean G {i:+.4f} (>= {GAIN:+.3f}) [" + ", ".join(f"{DETS[x].split()[0]} {v:+.3f}" for x, v in mx.items()) + f"]; "
                 f"(ii) worst detector {ii:+.4f} (>= {LOSS:+.3f}); (iii) false blame at the limit within the promise on every set: {'yes' if iii else 'NO'}; "
                 f"(iv) detectors adding to the control {iv} of 4 [" + ", ".join(f"{DETS[x].split()[0]} {v:+.3f}" for x, v in mc.items()) + f"]; "
                 f"(v) mean G without replay {v_:+.4f} (>= 0) -> {'KEEP' if ok else 'no'}")
    if len(passed) == 2 and set(S) == set(SETS):
        k = [nm for nm, (ok, _) in passed.items() if ok]
        if not k:
            choice = "none: E3's wrapper stays as it is"
        elif len(k) == 1:
            choice = k[0]
        else:
            a, b = passed["checks"][1], passed["checks + copy"][1]
            choice = "checks + copy" if b > a + TIE else "checks"
        L.append("E3 line, round 5: neither arm passes; E3's wrapper stays as it is" if choice.startswith("none") else f"E3 line, round 5: VOUCH around the detector + {choice} is kept")

    L += ["", "== E3 (plan 10) with the boundary fix of step 0a: its test on E1's four sets, from these files =="]
    if all(d in S for d in E1SETS):
        npass = 0
        for x, lab in DETS.items():
            ds = [d for d in E1SETS if ("around", x) in V[d]]
            fb = {}
            for d in ds:
                o = next(o for o in S[d].values() if (f"{x} alone", "lim") in o["code"])
                fb[d] = fb_limit(o, (f"VOUCH around {x}", "one" if d in SPLIT else "all"), ALPHA[d])
            ok_a = all(fb[d][1] <= ALPHA[d] for d in ds)
            md = float(np.mean([V[d]["around", x] - V[d]["alone", x] for d in ds]))
            npass += ok_a and md >= -0.020
            L.append(f"  {lab:15s} (a) {'yes' if ok_a else 'NO'} (" + ", ".join(f"{NAME[d]} {fb[d][0]:.3f}" for d in ds) + f"); (b) mean gain {md:+.3f} ["
                     + ", ".join(f"{NAME[d]} {V[d]['around', x] - V[d]['alone', x]:+.3f}" for d in ds) + "]")
        L.append(f"E3 with step 0a: {npass} of 4 detectors pass (needs 3) -> {'PASS' if npass >= 3 else 'NO PASS'}")
    else:
        L.append("  E1's four sets are not all complete yet")
    edge_report(S, L)
    per_kind(S, L)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
