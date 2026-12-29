"""E8 test (plan 10, written down before the run). Reads data/proc/e8/ only.

Task score: macro-F1 over the classes present (activities; plant: normal running and the 28 process faults), pooled over the windows of the
worlds; ICU: the CinC 2015 score (TP + TN) / (TP + TN + FP + 5 FN) over alarms. Phases: while a sensor is broken (medium and large faults, one
and two broken pooled), after it recovered, and runs without any fault. Every rule against W1 (equal weights) in points; 95% intervals from
10,000 resamples of worlds (people; ICU: patient records; plant: process faults, pooled over the five modes). Wearables are one field (DSADS
and REALDISP, weighted by their numbers of people).

A field passes if W8 minus W1 while broken has its interval above 0. E8 passes if at least two fields pass, W8 loses at most 0.5 points in
runs without faults in every field, and the trust wrongly taken from healthy sensors is within the promise. One-sided p of E8 = the second
smallest of the field p-values.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\e8_test.py      -> caf/results/e8/e8.txt
"""
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

KEEP, OUT, B = ROOT / "data" / "proc" / "e8", ROOT / "caf" / "results" / "e8" / "e8.txt", 10000
if len(sys.argv) > 1 and sys.argv[1] == "--dev":                            # code test on development data (PAMAP2) only
    KEEP, OUT, B = KEEP / "dev", KEEP / "dev" / "e8_dev.txt", 200
    ALPHA0, FIELD0 = None, {"wearables": ("pamap2",), "icu": ("cinc",), "plant": ("plant",)}
LOCKED = "--locked" in sys.argv[1:]                                        # E8R (plan 10): the locked round-2 sets, data/proc/e8r/
if LOCKED:
    KEEP, OUT = ROOT / "data" / "proc" / "e8r", ROOT / "caf" / "results" / "e8" / "e8r.txt"
ALPHA = {"dsads": 0.125, "realdisp": 0.10, "vtac": 0.10, "plant": 0.10, "pamap2": 0.125, "cinc": 0.10, "luo": 0.10, "hydraulic": 0.10, "vitaldb": 0.10}
FIELD = {"wearables": ("luo",), "icu": ("vitaldb",), "plant": ("hydraulic",)} if LOCKED else {"wearables": ("dsads", "realdisp"), "icu": ("vtac",), "plant": ("plant",)}
if "FIELD0" in globals():
    FIELD = FIELD0
PHASES = ("broken", "broken, one", "broken, two", "after", "no fault")


def score(C, icu):
    """C (..., K, K): rows true, columns predicted."""
    if icu:
        tn, fp, fn, tp = C[..., 0, 0], C[..., 0, 1], C[..., 1, 0], C[..., 1, 1]
        return (tp + tn) / np.maximum(tp + tn + fp + 5 * fn, 1)
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    sup, pred = C.sum(-1), C.sum(-2)
    f1 = 2 * tp / np.maximum(sup + pred, 1)
    return (f1 * (sup > 0)).sum(-1) / np.maximum((sup > 0).sum(-1), 1)


def confusions(data):
    """{rule: (worlds, phases, K, K)}, world ids, trust lost per fold."""
    R = [pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob(f"{data}_*.pkl"))]
    K, rules = R[0]["K"], list(R[0]["items"][0]["preds"])
    worlds = sorted({int(w) for r in R for it in r["items"] for w in it["world"]})
    wi = {w: i for i, w in enumerate(worlds)}
    C = {c: np.zeros((len(worlds), len(PHASES), K, K)) for c in rules}
    for r in R:
        for it in r["items"]:
            lab, w = it["lab"], np.array([wi[int(x)] for x in it["world"]])
            big = it["size"] in ("large", "none")
            masks = {"no fault": np.ones_like(lab, bool) if it["size"] == "none" else None,
                     "broken": it["on"] & (it["nb"] > 0)[:, None] if big and it["size"] != "none" else None,
                     "broken, one": it["on"] & (it["nb"] == 1)[:, None] if big and it["size"] != "none" else None,
                     "broken, two": it["on"] & (it["nb"] == 2)[:, None] if big and it["size"] != "none" else None,
                     "after": it["after"] & (it["nb"] > 0)[:, None] if big and it["size"] != "none" else None}
            for k, ph in enumerate(PHASES):
                m = masks[ph]
                if m is None:
                    continue
                m = m & (lab >= 0)
                ww = np.broadcast_to(w[:, None], lab.shape)[m]
                for c in rules:
                    np.add.at(C[c], (ww, k, lab[m], it["preds"][c][m]), 1)
    return C, worlds, [r["lost"] for r in R]


def per_world_lost(d):
    """Trust wrongly taken averaged per world (mean over a world's runs, then over worlds), as T4 defines it. Where each run's loss is kept
    (VTaC; ICU: true alarms only), from those; where every world has the same number of runs without faults, it equals the mean over runs."""
    R = [pickle.loads(p.read_bytes()) for p in sorted(KEEP.glob(f"{d}_*.pkl"))]
    if all("lost_run" in r for r in R):
        v = []
        for r in R:
            t, w, x = r["lost_true"], r["lost_record"], r["lost_run"]
            v += [x[t & (w == u)].mean() for u in np.unique(w[t])]
        return f"{np.mean(v):.4f} over {len(v)} worlds (mean over runs {np.mean([r['lost'] for r in R]):.4f})"
    n = [np.unique(np.concatenate([np.asarray(it["world"]) for it in r["items"] if it["size"] == "none"]), return_counts=True)[1] for r in R]
    if all(c.min() == c.max() for c in n):
        return "equal to the mean over runs (every world has the same number of runs without faults)"
    return "not computable from the saved files"


def main():
    L = [("E8R test (plan 10, E8R, written down on 2026-12-27 before the run): E8's test on the locked round-2 sets (Luo walking surface, the "
          "rig's valve condition, VitalDB ventricular rhythm; macro-F1). Reads data/proc/e8r/." if LOCKED else __doc__.splitlines()[0]), ""]
    g, verdict, P, side = np.random.default_rng(0), {}, {}, []
    D = {d: confusions(d) for f in FIELD.values() for d in f if list(KEEP.glob(f"{d}_*.pkl"))}
    for field, ds in FIELD.items():
        ds = [d for d in ds if d in D]
        if not ds:
            L.append(f"{field}: no runs yet")
            continue
        L.append(f"== {field} ==")
        wts = [len(D[d][1]) for d in ds]
        for d in ds:
            C, worlds, lost = D[d]
            icu = d in ("vtac", "cinc")
            L.append(f"  {d}: {len(worlds)} worlds, trust wrongly taken from healthy sensors {np.mean(lost):.3f} (promise {ALPHA[d]})")
            L.append(f"    per world, as T4 (plan 5.14, step 0b-1; shown, not the written test): {per_world_lost(d)}")
            side.append(np.mean(lost) <= ALPHA[d] + 1e-9)
            L.append(f"    {'rule':26s}" + "".join(f"{ph:>22s}" for ph in PHASES))
            base = score(C["W1 equal"].sum(0), icu)
            for c in C:
                s = score(C[c].sum(0), icu)
                L.append(f"    {c:26s}" + "".join(f"{s[k]:8.3f} ({100 * (s[k] - base[k]):+5.1f})      " for k in range(len(PHASES))))
        d0, boot = [], []
        for d in ds:
            C, worlds, _ = D[d]
            icu = d in ("vtac", "cinc")
            s8, s1 = score(C["W8 trust"].sum(0), icu), score(C["W1 equal"].sum(0), icu)
            d0.append(100 * (s8 - s1))
        d0 = np.average(d0, axis=0, weights=wts)
        for _ in range(B):
            dd = []
            for d in ds:
                C, worlds, _ = D[d]
                n = np.bincount(g.integers(0, len(worlds), len(worlds)), minlength=len(worlds)).astype(float)
                icu = d in ("vtac", "cinc")
                s8 = score(np.tensordot(n, C["W8 trust"], 1), icu)
                s1 = score(np.tensordot(n, C["W1 equal"], 1), icu)
                dd.append(100 * (s8 - s1))
            boot.append(np.average(dd, axis=0, weights=wts))
        boot = np.array(boot)
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        k, kc = PHASES.index("broken"), PHASES.index("no fault")
        p = float((np.sum(boot[:, k] <= 0) + 1) / (B + 1))
        verdict[field], P[field] = lo[k] > 0, p
        side.append(d0[kc] >= -0.5)
        L.append(f"  FIELD {field}: W8 minus W1 while broken {d0[k]:+.1f} points [{lo[k]:+.1f}, {hi[k]:+.1f}], one-sided p {p:.4f} -> {'PASS' if lo[k] > 0 else 'no pass'}; "
                 f"without faults {d0[kc]:+.1f} [{lo[kc]:+.1f}, {hi[kc]:+.1f}] (may lose at most 0.5)")
        L.append("")
    if len(verdict) == 3:
        ps = sorted(P.values())
        ok = sum(verdict.values()) >= 2 and all(side)
        L.append(f"{'E8R' if LOCKED else 'E8'} main test: {'PASS' if ok else 'NO PASS'} ({sum(verdict.values())} of 3 fields; side conditions {'met' if all(side) else 'NOT met'}); one-sided p {ps[1]:.4f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
