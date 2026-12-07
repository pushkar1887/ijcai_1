"""X12-R1 (plan, "X12-R1: unit-level LTT", registered 2026-12-07 before any run).

On X12's stored rows (unit, max belief, correct). Per unit u and tau: r_u(tau) = error rate among u's windows with
max belief >= tau (0 if none). H0(tau): mean_u r_u(tau) > eps, Hoeffding-Bentkus p-value with n = number of
calibration units, fixed sequence over a descending extended grid. Same 200 unit splits as X12 (seed 12).
Violation: the test units' mean r_u(tau_hat) > eps; the window-pooled test risk is reported beside it.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x12_r1.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

from caf.eval import ltt  # noqa: E402

IN = ROOT / "caf" / "results" / "x12"
OUT = IN / "r1"
EPS, DELTA, N_SPLIT, SEED = 0.10, 0.10, 200, 12
GRID = (1 - 1e-6, 1 - 1e-5, 1 - 1e-4, 0.999, 0.995) + ltt.GRID
DATA = (("PAMAP2", "pamap2"), ("TEP", "tep"), ("Sleep-EDF", "sleep"))


def unit_risks(u, b, c, units, tau):
    """(len(units),) error rate among each unit's windows with max belief >= tau (0 if none); pooled (risk, coverage)."""
    out = np.zeros(len(units))
    for i, k in enumerate(units):
        m = (u == k) & (b >= tau)
        out[i] = float(1.0 - c[m].mean()) if m.any() else 0.0
    sel = np.isin(u, units) & (b >= tau)
    n = int(np.isin(u, units).sum())
    return out, (float(1.0 - c[sel].mean()) if sel.any() else 0.0), sel.sum() / max(n, 1)


def unit_ltt(u, b, c, cal_units):
    tau_hat = None
    for tau in GRID:
        r, _, _ = unit_risks(u, b, c, cal_units, tau)
        if ltt.hb_pvalue(float(r.mean()), len(cal_units), EPS) <= DELTA:
            tau_hat = tau
        else:
            break
    return tau_hat


def run(rows):
    u = np.array([r[0] for r in rows])
    b = np.array([r[1] for r in rows])
    c = np.array([r[2] for r in rows], bool)
    rng = np.random.default_rng(SEED)
    uu = np.unique(u)
    out = dict(n_units=len(uu), n_cal=len(uu) // 2, splits=[])
    for _ in range(N_SPLIT):
        cal_u = rng.choice(uu, len(uu) // 2, replace=False)
        test_u = np.setdiff1d(uu, cal_u)
        tau = unit_ltt(u, b, c, cal_u)
        if tau is None:
            out["splits"].append(dict(tau=None, unit_risk=0.0, pooled_risk=0.0, coverage=0.0))
            continue
        r, pr, cov = unit_risks(u, b, c, test_u, tau)
        out["splits"].append(dict(tau=float(tau), unit_risk=float(r.mean()), pooled_risk=pr, coverage=float(cov)))
    return out


def min_units(eps=EPS, delta=DELTA):
    """Smallest n at which HB can reject H0 with zero observed risk."""
    n = 1
    while ltt.hb_pvalue(0.0, n, eps) > delta:
        n += 1
    return n


def summarize(R):
    L = [f"X12-R1 unit-level LTT on X12's stored rows: eps = {EPS}, delta = {DELTA}, {N_SPLIT} unit splits (seed {SEED}); "
         f"extended descending grid ({len(GRID)} values, from 1 - 1e-6). HB needs >= {min_units()} calibration units to "
         "reject at zero observed risk.", ""]
    for name, _ in DATA:
        d = R[name]
        s = d["splits"]
        ab = sum(x["tau"] is None for x in s)
        viol = sum(x["unit_risk"] > EPS for x in s)
        vp = sum(x["pooled_risk"] > EPS for x in s)
        got = [x for x in s if x["tau"] is not None]
        med = (lambda k: float(np.median([x[k] for x in got])) if got else float("nan"))
        verdict = "no usable guarantee (abstains in > half the splits)" if ab > N_SPLIT / 2 else ("met" if viol <= DELTA * N_SPLIT else "not met")
        L.append(f"{name:<10} units {d['n_units']} (calibration {d['n_cal']}): abstain {ab}/{N_SPLIT}; violations (unit mean risk > eps) "
                 f"{viol}/{N_SPLIT}; pooled-window risk > eps {vp}/{N_SPLIT}; when a tau is chosen: tau median {med('tau'):.6f}, "
                 f"unit risk median {med('unit_risk'):.3f}, coverage median {med('coverage'):.3f} -> X12R-1 {verdict}")
    return "\n".join(L)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    R = {}
    for name, key in DATA:
        R[name] = run(json.loads((IN / f"{key}.json").read_text(encoding="utf-8"))["ltt"])
        print(f"{name} done", flush=True)
    (OUT / "results.json").write_text(json.dumps(R), encoding="utf-8")
    txt = summarize(R)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
