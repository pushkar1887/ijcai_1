"""X2: ERASE v3 on synthetic streams (part 1) and the raw-signal pipeline test (part 2). Plan §10, X2.

Run from D:\\ijcai:
  .venv\\Scripts\\python caf\\exp\\x02_pipeline.py synth      (part 1, numpy only, about 1 min)
  .venv\\Scripts\\python caf\\exp\\x02_pipeline.py pipeline   (part 2, trains small CNNs on the GPU)
Outputs: caf/results/x02/{synth_v3.json, synth_v3.txt, pipeline.json, pipeline.txt}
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

import synth  # noqa: E402
from caf.decode.erase import DECISIONS, decide, erase_v3  # noqa: E402

OUT = ROOT / "caf" / "results" / "x02"
COMMON = dict(K=4, sigma=1.0, rho=0.04, p_burst=0.03, burst_lens=[2, 4, 6])
H_GRID = (math.log(10), math.log(20), math.log(100), math.log(1000))
CELLS = ["clean-stable", "corrupted-stable", "clean-changing", "corrupted-changing", "overall",
         "delay|clean change", "delay|corrupted change", "risk@80%cov"]


def _logit(p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


H_ALARM = math.log(100)
AB_GRID = [(a, b) for a in (0.005, 0.02, 0.05) for b in (0.05, 0.2, 0.5)]


def burst_rates(d):
    """Burst start rate per clean channel-step and end rate (1 / mean length) from fault labels."""
    c = d["c"]
    on = c[:, 1:] & ~c[:, :-1]
    off = ~c[:, 1:] & c[:, :-1]
    alpha = on.sum() / max((~c[:, :-1]).sum(), 1)
    beta = off.sum() / max(c[:, :-1].sum(), 1)
    return float(alpha), float(beta)


def v3_beliefs(d, cfg, alpha, beta, quality, h=H_ALARM):
    """v3 decode of a synth.generate() stream. quality=True adds the quality reading's exact log-LR
    (q ~ N(kappa c, 1)): kappa q - kappa^2 / 2."""
    logs = synth.calibrated_loglik(d, cfg["amps"], COMMON["sigma"])
    A = synth.transition(COMMON["K"], COMMON["rho"])
    qlr = cfg["kappa"] * d["q"] - 0.5 * cfg["kappa"] ** 2 if quality else None
    return erase_v3(np.exp(logs), A, h, alpha=alpha, beta=beta, q_loglr=qlr)


def alarm_metrics(d, out, h, grace=2):
    """Sensor-alarm quality of one v3 run (CUSUM with reset: Gamma >= h marks an alarm event).
    detect      : bursts with at least one alarm event on their own channel while active
    isolate     : first alarm event inside a burst (any channel) is on the burst's channel alone
    precision   : alarm events in corrupted streams that fall on a corrupted channel-step (+ grace steps)
    """
    c = d["c"]
    alarm = out["Gamma"] >= h
    n, T, M = c.shape
    det, iso, n_b = 0, 0, 0
    for i, m in zip(*np.nonzero(c.any(1))):
        on = c[i, :, m].astype(int)
        starts = np.flatnonzero(np.diff(np.r_[0, on]) == 1)
        ends = np.flatnonzero(np.diff(np.r_[on, 0]) == -1) + 1
        for a, b in zip(starts, ends):
            n_b += 1
            det += int(alarm[i, a:b, m].any())
            anyal = np.flatnonzero(alarm[i, a:b].any(-1))
            if anyal.size:
                t1 = a + anyal[0]
                iso += int(alarm[i, t1, m] and alarm[i, t1].sum() == 1)
    near = c.copy()
    for k in range(1, grace + 1):
        near[:, k:] |= c[:, :T - k]
    stream_c = c.any((1, 2))
    al_c = alarm[stream_c]
    prec = float((al_c & near[stream_c]).sum() / max(al_c.sum(), 1))
    return {"bursts": n_b, "detect": det / max(n_b, 1), "isolate|detected": iso / max(det, 1),
            "alarm_precision": prec}


def decision_breakdown(d, out, tau=0.9):
    code, _ = decide(out["belief"], out["pi"] >= 0.5, tau)
    z = d["z"]
    emit = code == 0
    res = {DECISIONS[k]: float((code == k).mean()) for k in range(4)}
    res["acc|EMIT"] = float((out["belief"].argmax(-1) == z)[emit].mean())
    corr = d["c"].any(-1)
    res["coverage|corrupted"] = float(emit[corr].mean()) if corr.any() else float("nan")
    res["acc|EMIT,corrupted"] = float((out["belief"].argmax(-1) == z)[emit & corr].mean()) \
        if (emit & corr).any() else float("nan")
    return res


SCEN = dict(synth.SCENARIOS)
SCEN["S5  = S1 data, v3 label-free (no quality input) vs v2 with quality"] = \
    dict(synth.SCENARIOS["S1  M=3, informative quality (kappa=2), 50% of changes co-occur with a burst"])
# Added after S2 showed no gain (post hoc, logged): plan 5.4 says the syndrome pays only for faults longer
# than about h / L steps, and synth.py bursts last 2-6 steps. S6 = S2 with long bursts.
SCEN["S6  = S2 with LONG bursts (10-40 steps), no quality (plan 5.4 regime)"] = \
    dict(synth.SCENARIOS["S2  M=3, UNinformative quality (kappa=0)"], burst_lens=[10, 20, 40], p_burst=0.006, T=160)


def run_synth(n=3000, T=80, seeds=3):
    OUT.mkdir(parents=True, exist_ok=True)
    allres = {}
    t0 = time.time()
    for name, cfg in SCEN.items():
        tag = name[:2]
        per_seed, chosen = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(1000 + seed)            # same streams as synth.py
            TT, pb = cfg.get("T", T), cfg.get("p_burst", COMMON["p_burst"])
            bl = cfg.get("burst_lens", COMMON["burst_lens"])
            gen = lambda nn: synth.generate(nn, TT, COMMON["K"], cfg["amps"], COMMON["sigma"], COMMON["rho"],
                                            pb, bl, cfg["kappa"], cfg["couple"], cfg["common_mode"], rng)
            dev, test = gen(1000), gen(n)
            base = float(np.clip(dev["c"].mean(), 1e-3, 0.5))
            params = synth.tune(dev, cfg, base, COMMON)
            beliefs = synth.run_methods(test, cfg["amps"], COMMON["sigma"], COMMON["rho"], cfg["kappa"], base, params)
            res = {m: synth.evaluate(test, b) for m, b in beliefs.items()}
            variants = {"v3 label-free": False} if tag in ("S5", "S6") else {"v3 +quality": True, "v3 label-free": False}
            extra = {}
            for vname, q in variants.items():
                if q:                                            # burst prior from dev fault labels
                    alpha, beta = burst_rates(dev)
                else:                                            # label-free: tuned on dev STATE accuracy
                    acc = lambda ab: (v3_beliefs(dev, cfg, ab[0], ab[1], False)["belief"].argmax(-1)
                                      == dev["z"]).mean()
                    alpha, beta = max(AB_GRID, key=acc)
                out = v3_beliefs(test, cfg, alpha, beta, q)
                res[vname] = synth.evaluate(test, out["belief"])
                extra[vname] = {"alpha": alpha, "beta": beta, **alarm_metrics(test, out, H_ALARM),
                                **decision_breakdown(test, out)}
                # alarms on fully clean streams (validity of the model-based e-process, T3a)
                rng_c = np.random.default_rng(77 + seed)
                cl = synth.generate(1000, 400, COMMON["K"], cfg["amps"], COMMON["sigma"], COMMON["rho"], 0.0,
                                    COMMON["burst_lens"], cfg["kappa"], 0.0, cfg["common_mode"], rng_c)
                al = v3_beliefs(cl, cfg, alpha, beta, q)["Gamma"] >= H_ALARM
                # with renewal, ARL >= e^h per cycle means at most about e^-h alarm events per step
                extra[vname]["clean_alarm_events_per_channel_step"] = float(al.mean())
                first = np.where(al.any(1), al.argmax(1), 400)          # (n, M)
                extra[vname]["clean_mean_first_alarm_capped400"] = float(first.mean())
                chosen.append((vname, alpha, beta))
            res["_extra"] = extra
            per_seed.append(res)
        methods = [m for m in per_seed[0] if m != "_extra"]
        agg = {m: {k: (float(np.mean([s[m][k] for s in per_seed])), float(np.std([s[m][k] for s in per_seed])))
                   for k in CELLS} for m in methods}
        ex = {}
        for v in per_seed[0]["_extra"]:
            keys = [k for k in per_seed[0]["_extra"][v] if per_seed[0]["_extra"][v][k] is not None]
            ex[v] = {k: float(np.mean([s["_extra"][v][k] for s in per_seed])) for k in keys}
        allres[name] = {"cells": agg, "v3": ex, "h_chosen": chosen}
        print(f"\n=== {name}   ({time.time() - t0:.0f} s)")
        print(f"{'method':<22}" + "".join(f"{c[:16]:>17}" for c in CELLS))
        for m in methods:
            print(f"{m:<22}" + "".join(f"{agg[m][c][0]:>11.3f}±{agg[m][c][1]:<5.3f}" for c in CELLS))
        for v, e in ex.items():
            print(f"  {v}: " + ", ".join(f"{k}={val:.3f}" for k, val in e.items()))
    with open(OUT / "synth_v3.json", "w") as fh:
        json.dump(allres, fh, indent=1)
    return allres


def synth_summary(R):
    keyS = {k[:2]: k for k in R}
    L = ["X2 part 1: ERASE v3 on the synthetic scenarios of synth.py (3 seeds x 3000 test streams; T = 80, S6 T = 160).",
         "v2 = 'CAF (per-channel)' (uses quality); v2-noq = 'CAF w/o quality' (base rate only). v3+q: burst prior",
         "from dev fault labels + exact quality LR. v3-free: no quality, burst prior tuned on dev STATE accuracy.", ""]

    def cell(s, m, c):
        return R[keyS[s]]["cells"][m][c][0]
    for s in ("S1", "S2", "S3", "S4", "S5", "S6"):
        has_q = "v3 +quality" in R[keyS[s]]["cells"]
        for c in ("clean-stable", "corrupted-stable", "clean-changing", "corrupted-changing", "overall"):
            row = f"{s} {c:<19} v2 {cell(s, 'CAF (per-channel)', c):.3f}  v2-noq {cell(s, 'CAF w/o quality', c):.3f}  "
            if has_q:
                d = cell(s, 'v3 +quality', c) - cell(s, 'CAF (per-channel)', c)
                row += f"v3+q {cell(s, 'v3 +quality', c):.3f} ({d:+.3f} vs v2)  "
            d = cell(s, 'v3 label-free', c) - cell(s, 'CAF w/o quality', c)
            row += (f"v3-free {cell(s, 'v3 label-free', c):.3f} ({d:+.3f} vs v2-noq)  "
                    f"gated-HMM {cell(s, 'Gated-HMM (fused)', c):.3f}  oracle {cell(s, 'Oracle (true c)', c):.3f}")
            L.append(row)
        L.append("")
    for s in ("S1", "S2", "S3", "S4", "S5", "S6"):
        for v, e in R[keyS[s]]["v3"].items():
            L.append(f"{s} {v:<14} alpha={e['alpha']:.3f} beta={e['beta']:.2f} | alarms (h = log 100): "
                     f"detect={e['detect']:.3f} isolate={e['isolate|detected']:.3f} precision={e['alarm_precision']:.3f} "
                     f"clean-stream events/ch-step={e['clean_alarm_events_per_channel_step']:.4f} (bound ~0.01) | "
                     f"E7 at tau 0.9: EMIT={e['EMIT']:.3f} acc|EMIT={e['acc|EMIT']:.3f} "
                     f"D-SENSOR={e['DEFER-SENSOR']:.3f} D-INCONS={e['DEFER-INCONSISTENT']:.3f} "
                     f"D-AMBIG={e['DEFER-AMBIGUOUS']:.3f}")
    return "\n".join(L)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "synth"
    if what == "synth":
        R = run_synth()
        txt = synth_summary(R)
        (OUT / "synth_v3.txt").write_text(txt, encoding="utf-8")
        print("\n" + txt)
    elif what == "synth-summary":
        R = json.loads((OUT / "synth_v3.json").read_text())
        print(synth_summary(R))
    elif what == "pipeline":
        from x02_raw import main as raw_main  # noqa: E402
        tag = "_v31" if "--v31" in sys.argv else ""     # v3.1 validation: new files, originals kept
        if "--recheck" in sys.argv:          # independent data seed and model seed (X2 recheck)
            raw_main(seed=1, data_seed=2028, tag="_recheck_seed1_data2028" + tag)
        else:
            raw_main(tag=tag)
