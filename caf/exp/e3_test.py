"""E3 test (plan 10, written down on 2026-12-27 before any run). Reads data/proc/e3/ (and data/proc/dev2/ for VOUCH-3, shown for scale).

Per detector (B3 PCA, B4 regression, B5 autoencoder, B6 GDN) and E1 dataset, three arms on the same fits: alone at its own threshold, alone
with the world-wise limit (step 5 only), and VOUCH around it (steps 2 to 5). Cases as E1: one broken sensor, medium and large faults, stuck
left out; promise 0.125 on DSADS, 0.10 elsewhere. Pass per detector: (a) VOUCH around it, at the promised limit, has a measured false blame
not above the promise beyond its 95% interval (10,000 resamples of worlds) in any of its datasets; (b) at equal measured false blame equal
to the promise, its net right minus the detector's alone, averaged over the detector's datasets (each the same weight), is at least -0.020.
E3 passes if (a) and (b) hold for at least 3 of the 4 detectors.

--locked: E3R (written down on 2026-12-27 before the run): the same test on the three locked round-2 sets (Luo 2020, the hydraulic rig,
VitalDB; data/proc/e3r/), every fold checked against E1R's cases (data/proc/e1r/); VOUCH-3 for scale from E1R-2 (data/proc/e1r2/).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e3_test.py [--locked]     -> caf/results/e3/e3.txt (e3r.txt)
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "caf" / "exp")]
import numpy as np  # noqa: E402

from caf import bench  # noqa: E402
import e1_test as t  # noqa: E402

LOCKED = "--locked" in sys.argv[1:]
B = 10000
if LOCKED:                                                                  # E3R: the locked round-2 sets, E1R's cases, VOUCH-3 of E1R-2
    KEEP, DEV, E1DIR = ROOT / "data" / "proc" / "e3r", ROOT / "data" / "proc" / "e1r2", ROOT / "data" / "proc" / "e1r"
    OUT, CTX = ROOT / "caf" / "results" / "e3" / "e3r.txt", (("vouch", "VOUCH"), "VOUCH-3 (its own relations, E1R-2")
    SETS = ("luo", "hydraulic", "vitaldb")
else:
    KEEP, DEV, E1DIR = ROOT / "data" / "proc" / "e3", ROOT / "data" / "proc" / "dev2", ROOT / "data" / "proc" / "e1"
    OUT, CTX = ROOT / "caf" / "results" / "e3" / "e3.txt", (("r4a", "R4A copy"), "VOUCH-3 (its own relations, sweep r4a")
    SETS = ("dsads", "realdisp", "vtac", "plant")
NAME = {"dsads": "DSADS", "realdisp": "REALDISP", "vtac": "VTaC", "plant": "multi-mode TEP", "luo": "Luo 2020", "hydraulic": "hydraulic rig",
        "vitaldb": "VitalDB"}
SPLIT = {"vtac", "vitaldb"}
DETS = {"pca": "B3 PCA", "reg": "B4 regression", "ae": "B5 autoencoder", "gdn": "B6 GDN"}
ALPHA = t.ALPHA | {"luo": 0.10, "hydraulic": 0.10, "vitaldb": 0.10}
TOL = -0.020


def load(data, what):
    """Stacked E3 folds of one run, checked against E1's outcome files of the same folds (the same cases, fault names and worlds)."""
    fs = sorted(KEEP.glob(f"{data}_{what}_*_*.pkl"))
    if not fs:
        return None
    o = bench.stack([pickle.loads(p.read_bytes()) for p in fs])
    ref = bench.stack([pickle.loads((E1DIR / f"{data}_vouch_{p.name.split('_', 2)[2]}").read_bytes()) for p in fs])
    assert ((o["meta"] == ref["meta"]).all() and (o["fam"] == ref["fam"]).all() and (o["world"] == ref["world"]).all()), f"{data} {what}: not E1's cases"
    o["nfold"], o["names"] = len(fs), [p.name.split("_", 2)[2] for p in fs]
    return o


def vouch3(data, ref):
    """VOUCH-3 with its own relations on the same cases (development: sweep r4a, "R4A copy"; E3R: E1R-2's outcome files), or None."""
    fs = [DEV / f"{data}_{CTX[0][0]}_{n}" for n in ref["names"]]
    if not all(p.exists() for p in fs):
        return None
    o = bench.stack([pickle.loads(p.read_bytes()) for p in fs])
    if not ((o["meta"] == ref["meta"]).all() and (o["fam"] == ref["fam"]).all()):
        return None
    return o, (CTX[0][1], "one" if data in SPLIT else "all")


def main():
    L = [("E3R test (plan 10, E3R, written down on 2026-12-27 before the run): E3's test on the locked round-2 sets. Reads data/proc/e3r/, "
          "data/proc/e1r/ and data/proc/e1r2/." if LOCKED else __doc__.splitlines()[0]), ""]
    g = np.random.default_rng(0)
    res = {d: {} for d in DETS}
    for data in SETS:
        O = {w: load(data, w) for w in ("linear", "learned")}
        O = {w: o for w, o in O.items() if o is not None}
        if not O:
            L.append(f"== {NAME[data]}: no runs yet ==")
            continue
        al = ALPHA[data]
        a = bench.ALPHAS.index(al)
        rule = "one" if data in SPLIT else "all"
        folds = ", ".join(f"{w} {o['nfold']} folds" for w, o in O.items())
        L.append(f"== {NAME[data]}: promise {al} (one broken sensor, medium and large faults, stuck left out); {folds} ==")
        L.append("  detector          arm                        false blame [95% interval]   net right   | at equal false blame " + f"{al}")
        ref = max(O.values(), key=lambda o: len(o["meta"]))
        v3 = vouch3(data, ref)
        if v3 is not None:
            n_ = len(np.unique(ref["world"]))
            Wv = t.per_world(*v3, bench.select(ref))
            L.append(f"  {CTX[1]}; folds of {'the learned run' if ref is O.get('learned') else 'the linear run'})"
                     f"                   | {t.at_equal(*Wv, np.arange(n_), al):.3f}")
        for d, lab in DETS.items():
            o = next((o for w, o in O.items() if f"{d} alone" in {q[0] for q in o["code"]}), None)
            if o is None:
                continue
            s = bench.select(o)
            n = len(np.unique(o["world"]))
            every = np.arange(n)
            q = {"own": (f"{d} alone", "own"), "lim": (f"{d} alone", "lim"), "vouch": (f"VOUCH around {d}", rule)}
            W = {k: t.per_world(o, x, s) for k, x in q.items()}
            eqv = {k: t.at_equal(*W[k], every, al) for k in q}
            row = {}
            for k, arm in (("own", "alone, its own threshold"), ("lim", "alone, world-wise limit"), ("vouch", "VOUCH around it")):
                fb = bench.by_world(o["false"][q[k]][a].astype(float), o["world"])[1]
                m_, lo, hi = bench.ci(fb)
                nr = bench.net(o, q[k], a, s)[1].mean()
                row[k] = (m_, lo, hi, nr)
                L.append(f"  {lab:17s} {arm:26s} {m_:.3f} [{lo:.3f}, {hi:.3f}]          {nr:.3f}     | {eqv[k]:.3f}")
            boot = []
            for _ in range(B):
                i = g.integers(0, n, n)
                boot.append(t.at_equal(*W["vouch"], i, al) - t.at_equal(*W["lim"], i, al))
            lo, hi = np.quantile(boot, [.025, .975])
            L.append(f"  {'':17s} VOUCH around it minus alone, at equal false blame: {eqv['vouch'] - eqv['lim']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            res[d][data] = dict(fb=row["vouch"], own_fb=row["own"][0], diff=eqv["vouch"] - eqv["lim"], al=al)
        L.append("")
    L.append("== Pass line, per detector ==")
    npass = 0
    for d, lab in DETS.items():
        r = res[d]
        if not r:
            L.append(f"  {lab}: no runs yet")
            continue
        ok_a = all(x["fb"][1] <= x["al"] for x in r.values())
        md = float(np.mean([x["diff"] for x in r.values()]))
        ok_b = md >= TOL
        npass += ok_a and ok_b
        fbv = ", ".join(f"{NAME[k]} {x['fb'][0]:.3f}" for k, x in r.items())
        fbo = ", ".join(f"{NAME[k]} {x['own_fb']:.3f}" for k, x in r.items())
        L.append(f"  {lab:17s} (a) false blame at the promised limit within the promise: {'yes' if ok_a else 'NO'} ({fbv}); "
                 f"(b) mean gain at equal false blame {md:+.3f} -> {'yes' if ok_b else 'NO'}; alone at its own threshold: {fbo}")
    done = all(res[d] for d in DETS)
    L.append(f"{'E3R' if LOCKED else 'E3'}: {npass} of 4 detectors pass (needs 3) -> {'PASS' if npass >= 3 else 'NO PASS' if done else 'not complete'}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
