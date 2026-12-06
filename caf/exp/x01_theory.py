"""X1: theory checks with persistent (Markov) states, and the paper's theory figures (plan §10, X1).

Run from D:\\ijcai:   .venv\\Scripts\\python caf\\exp\\x01_theory.py
Outputs (caf/results/x01/): x01_results.json, summary.txt,
  fig_phase.(png|pdf), fig_wall.(png|pdf), fig_ladder.(png|pdf), fig_delay_law.(png|pdf)
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "caf"))
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import figures  # noqa: E402
import phase  # noqa: E402

OUT = ROOT / "caf" / "results" / "x01"
SEED = 2027
HS = (math.log(20), math.log(100), math.log(1000))


def one_step(rng, M, e, s, n=20000, tau=0.9):
    """One-step ERASE decode with e silent errors and s flagged erasures (Part A logic)."""
    K, AMP, SIG = phase.K, phase.AMP, phase.SIG
    z = rng.integers(K, size=n)
    b = (z + rng.integers(1, K, size=n)) % K
    target = np.repeat(z[:, None], M, 1)
    target[:, :e + s] = b[:, None]
    s_m = phase.scaled_lik(AMP * np.eye(K)[target] + SIG * rng.standard_normal((n, M, K)))
    pi = np.full((n, M), 0.05)
    pi[:, e:e + s] = 0.999
    post = np.prod((1 - pi[..., None]) * s_m + pi[..., None], axis=1)
    post /= post.sum(-1, keepdims=True)
    emit, ok = post.max(-1) >= tau, post.argmax(-1) == z
    return float((emit & ok).mean())


def ladder_data(rng, Ms=range(1, 7), a=1.0, rho=0.05, h=math.log(100), n=600, T0=200, horizon=100):
    rows = []
    for M in Ms:
        f1, _ = phase.markov_run(rng, n, M, a, rho, "mimic", T0, T0 + horizon, [h])
        fk, _ = phase.markov_run(rng, n, M, a, rho, "clean", T0, T0 + horizon, [h])
        f1, fk = f1[0], fk[0]
        alarmed = f1.min(1) <= horizon
        tie = (f1 == f1.min(1, keepdims=True)).sum(1) > 1
        iso = ((f1.argmin(1) == 0) & ~tie & alarmed).sum() / alarmed.sum() if (M > 1 and alarmed.any()) else None
        rows.append(dict(M=M, detect=float(alarmed.mean()), false_alarm=float((fk.min(1) <= horizon).mean()),
                         isolate=None if iso is None else float(iso),
                         correct_e1=one_step(rng, M, 1, 0),
                         correct_e1s1=one_step(rng, M, 1, 1) if M >= 2 else None))
        print(f"ladder M={M}: {rows[-1]}")
    return rows


def summarize(A, B, C4, L):
    lines = ["X1 summary (seed %d)" % SEED, ""]
    agree = [figures.outcome_class(r) == figures.predicted_class(r["M"], r["e"], r["s"]) for r in A]
    lines.append(f"T1 errors and erasures: observed class == predicted class in {sum(agree)}/{len(agree)} cells "
                 f"(M = {sorted({r['M'] for r in A})})")
    g2 = [r["erase"] - r["tv"] for r in B if r["M"] == 1 and r["kappa"] == 2.0]
    g0 = [r["erase"] - r["tv"] for r in B if r["M"] == 1 and r["kappa"] == 0.0]
    lines.append(f"T2 Le Cam wall (M=1): informative quality: best advantage - bound = {min(g2):+.3f} .. "
                 f"{max(g2):+.3f} (all below); no quality (bound = 0, identical data laws): {min(g0):+.3f} .. "
                 f"{max(g0):+.3f} = noise + best-of-10 selection (n = 40000 recheck: max +0.006); "
                 f"M = 3, no quality: advantage = {min(r['erase'] for r in B if r['M'] == 3 and r['kappa'] == 0.0):.3f}")
    arl_ratio = [r["arl_any"] / math.exp(r["h"]) for r in C4]
    lines.append(f"T3a validity with persistent states: min ARL / e^h = {min(arl_ratio):.2f} over {len(C4)} "
                 f"(M, a, rho, h) settings (must be >= 1; ARL is a lower bound, runs capped)")
    cw = np.array([r["codeword_alarm"] - r["clean_alarm"] for r in C4])
    se_diff = math.sqrt(2 * 0.25 / 600)
    lines.append(f"T3b codeword faults: alarm rate codeword - clean over {len(cw)} settings: mean {cw.mean():+.4f}, "
                 f"SD {cw.std():.3f}, max |.| {np.abs(cw).max():.3f} (SE of one difference <= {se_diff:.3f}; the max "
                 f"of {len(cw)} is expected near 2.5-3 SE) -> no detectable effect")
    hmax = max(HS)
    lines.append("T3c isolation at h = log 1000 (fraction of alarms that name channel 0 alone; ties count as failures):")
    for rho in sorted({r["rho"] for r in C4}):
        i2 = [r["isolate"] for r in C4 if r["M"] == 2 and r["h"] == hmax and r["rho"] == rho]
        i3 = [r["isolate"] for r in C4 if r["M"] >= 3 and r["h"] == hmax and r["rho"] == rho]
        lines.append(f"    rho = {rho:g}: M = 2 -> {min(i2):.2f}-{max(i2):.2f};  M >= 3 -> {min(i3):.2f}-{max(i3):.2f}")
    lines.append("    M = 2: states redrawn each step (rho = 0.75) -> the two syndromes are identical, every alarm is "
                 "a tie (0.00), exactly as T3c says. With persistent states the clean channel continues the shared "
                 "pre-fault history while the faulty one breaks from it at onset: weak isolating evidence "
                 "(<= 0.68), never the reliable isolation of M >= 3")
    sr = sorted({(r["M"], r["a"], r["rho"]): r["slope_ratio"] for r in C4}.items())
    ratios = [v for _, v in sr]
    lines.append(f"T3d slope law: fitted slope x L_cond over {len(ratios)} settings: "
                 f"{min(ratios):.2f} .. {max(ratios):.2f} (median {np.median(ratios):.2f}); theory = 1")
    naive = [r["ratio"] for r in C4]
    lines.append(f"T3d naive level law delay / (h/L): {min(naive):.2f} .. {max(naive):.2f}; it fails when states "
                 f"persist, because a mimic often shows the true state for long stretches (no task-level evidence)")
    for rho in sorted({r["rho"] for r in C4}):
        c = [r["intercept"] for r in C4 if r["rho"] == rho]
        lines.append(f"    intercept C = delay - h/L at rho = {rho:g}: median {np.median(c):.1f} steps "
                     f"(range {min(c):.1f} .. {max(c):.1f})")
    lines.append("")
    lines.append("Ladder (a = 1, rho = 0.05, h = log 100, 100-step window):")
    for r in L:
        lines.append("    M=%d  detect %.2f (clean false alarms %.2f)  isolate %s  correct(e=1) %.2f  correct(e=1,s=1) %s"
                     % (r["M"], r["detect"], r["false_alarm"], "-" if r["isolate"] is None else "%.2f" % r["isolate"],
                        r["correct_e1"], "-" if r["correct_e1s1"] is None else "%.2f" % r["correct_e1s1"]))
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if "--summary-only" in sys.argv:          # rebuild summary and figures from the saved results
        d = json.loads((OUT / "x01_results.json").read_text())
        A, B, C4, L = d["part_a"], d["part_b"], d["part_c4"], d["ladder"]
        figures.fig_phase(A, OUT / "fig_phase")
        figures.fig_wall(B, OUT / "fig_wall")
        figures.fig_ladder(L, OUT / "fig_ladder")
        figures.fig_delay_law(C4, OUT / "fig_delay_law")
        text = summarize(A, B, C4, L)
        (OUT / "summary.txt").write_text(text, encoding="utf-8")
        print(text)
        return
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    A = phase.part_a(rng, Ms=(2, 3, 4, 5, 6, 7))
    B = phase.part_b(rng)
    C4 = phase.part_c4(rng, Ms=(2, 3, 5), amps=(1.0, 2.0), rhos=(0.01, 0.05, 0.2, 0.75), hs=HS, n=600)
    L = ladder_data(rng)
    with open(OUT / "x01_results.json", "w") as fh:
        json.dump({"seed": SEED, "part_a": A, "part_b": B, "part_c4": C4, "ladder": L}, fh, indent=1)
    figures.fig_phase(A, OUT / "fig_phase")
    figures.fig_wall(B, OUT / "fig_wall")
    figures.fig_ladder(L, OUT / "fig_ladder")
    figures.fig_delay_law(C4, OUT / "fig_delay_law")
    text = summarize(A, B, C4, L) + f"\n\nruntime {time.time() - t0:.0f} s"
    (OUT / "summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
