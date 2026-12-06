"""X7 PAMAP2 half (plan "X7 (PAMAP2 half): registered 2026-12-06"): task vs physical parity, and the Kalman syndrome.

Three syndromes on identical windows (cached fold models, M = 3): task (z-syndrome on the heads), learned physical
(critic, minimum over partners) and Kalman physical (leave-one-IMU-out Kalman on step cadence; exact under its model,
so neither conformalised nor tempered). Mimic episodes (one silent IMU at a time) and the clean test stream.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x07_parity.py [--summary]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "caf" / "exp"))

import numpy as np  # noqa: E402

import runner  # noqa: E402
import x03_pamap2 as x3  # noqa: E402
import x04_unseen as x4  # noqa: E402
import x05_ladder as x5  # noqa: E402
from caf import pipe  # noqa: E402
from caf.data import inject  # noqa: E402
from caf.data.splits import load_json  # noqa: E402
from caf.decode.kalman import loo_syndrome_scalar  # noqa: E402

OUT = ROOT / "caf" / "results" / "x07"
HS = (math.log(20), math.log(100), math.log(1000))
N_SCHED = 3
SYN = ("task (z)", "learned physical (critic)", "Kalman physical (cadence)", "Kalman, plain moments (post hoc)")
# The registered Kalman uses robust (MAD) moments. The smoke run showed clean mean log e > 0: most IMU pairs share the
# same FFT peak bin, so the MAD of the differences is tiny and harmonic jumps become huge Gaussian outliers. The post hoc
# variant uses plain moments (the heavy tails enter v). Labelled post hoc in every output.


def cadence(W, fs=x3.FS, frac_min=0.5):
    """Dominant 0.5-3.5 Hz frequency of the 3 accelerometer axes per window and IMU; NaN without a rhythm."""
    acc = W[:, :, 0:3, :] - W[:, :, 0:3, :].mean(-1, keepdims=True)
    nfft = 1024
    P = (np.abs(np.fft.rfft(acc * np.hanning(W.shape[-1]), n=nfft, axis=-1)) ** 2).sum(2)      # (n, M, F)
    f = np.fft.rfftfreq(nfft, 1.0 / fs)
    band, tot = (f >= 0.5) & (f <= 3.5), (f > 0.2) & (f < 20)
    pb = P[..., band]
    frac = pb.sum(-1) / np.maximum(P[..., tot].sum(-1), 1e-12)
    out = f[band][pb.argmax(-1)]
    out[frac < frac_min] = np.nan
    return out


def kalman_params(streams, ids):
    """Robust moments on clean training windows: v from pairwise IMU differences, q from steps of the mean."""
    dif, dm = [], []
    for i in ids:
        W, nf, _, _ = runner.stream_windows(streams[i]["X"], streams[i]["y"], x3.WIN, x3.HOP)
        c = cadence(W)
        c[nf > 0.2] = np.nan
        for m in range(3):
            for j in range(m + 1, 3):
                d = c[:, m] - c[:, j]
                dif.append(d[~np.isnan(d)])
        full = ~np.isnan(c).any(1)
        mean = np.where(full, np.nan_to_num(c).mean(1), np.nan)
        dd = np.diff(mean)
        dm.append(dd[~np.isnan(dd)])
    rv = lambda x: (1.4826 * np.median(np.abs(x - np.median(x)))) ** 2       # noqa: E731
    dif, dm = np.concatenate(dif), np.concatenate(dm)
    v = rv(dif) / 2.0
    vp = float(dif.var()) / 2.0                                                # post hoc: plain moments
    return {"v": float(v), "q": float(max(rv(dm) - 2.0 * v / 3.0, 1e-4)),
            "v_plain": vp, "q_plain": float(max(dm.var() - 2.0 * vp / 3.0, 1e-4))}


def syndromes(fold, kp, W, nanfrac):
    sc = runner.score_windows(fold, W, nanfrac)
    crit, _ = runner.detector_loge(fold, sc)
    cr = np.where(np.isnan(crit).all(-1), 0.0, np.nanmin(np.where(np.isnan(crit).all(-1, keepdims=True), 0.0, crit), -1))
    raw = pipe.z_raw_loge(sc["s"], fold["A"], fold["nu"])
    z = fold["temper"]["z"][0] * pipe.conformal_loge(raw, fold["cal_z"], seed=3, groups=sc["groups"],
                                                      cal_groups=fold["cal_groups"])
    z[sc["erased"]] = 0.0
    c = cadence(W)
    c[sc["erased"]] = np.nan
    kal = -loo_syndrome_scalar(c, 1.0, kp["q"], kp["v"])               # log e = -sigma (exact under the model)
    kalp = -loo_syndrome_scalar(c, 1.0, kp["q_plain"], kp["v_plain"])
    return {SYN[0]: z, SYN[1]: cr, SYN[2]: kal, SYN[3]: kalp}, sc


def cusum_alarms(le, h):
    G = np.zeros(le.shape[1])
    n = 0
    for t in range(len(le)):
        G = np.maximum(0.0, G + le[t])
        hit = G >= h
        n += int(hit.sum())
        G[hit] = 0.0
    return n


def run_fold(raw, fd, log):
    t0 = time.time()
    fold, streams = x4.get_fold(raw, fd, log)
    test = fd["test"][0]
    kp = kalman_params(streams, fd["train"])
    X, y = streams[test]["X"], streams[test]["y"]
    W, nanfrac, starts, lab = runner.stream_windows(X, y, x3.WIN, x3.HOP)
    le, sc = syndromes(fold, kp, W, nanfrac)
    res = {"subject": test, "kalman": kp, "clean_steps": len(W),
           "clean": {s: {"mean_le": float(np.mean(v[~sc["erased"]])),
                         "alarms": [cusum_alarms(v, h) for h in HS]} for s, v in le.items()},
           "cadence_coverage": float(np.mean(~np.isnan(cadence(W))))}
    rng = np.random.default_rng(7000 + test)
    ch = pipe.sample_changes(y)
    eps = {s: [] for s in SYN}
    for _ in range(N_SCHED):
        faults = x5.episode_faults(len(X), rng, ch, [0, 1, 2], 1, 0)
        Xf, mask = inject.inject(X, faults)
        W, nanfrac, starts, lab = runner.stream_windows(Xf, y, x3.WIN, x3.HOP)
        le, sc = syndromes(fold, kp, W, nanfrac)
        loco = np.isin(lab, x3.LOCO_IDX)
        for f in faults:
            a = int(np.searchsorted(starts, f.start))
            b = int(np.searchsorted(starts, f.end - x3.WIN, side="right"))
            if b - a < 5:
                continue
            j = f.sensor
            for s, v in le.items():
                seg = v[a:b]
                rec = {"L": float(seg[:, j].mean()), "loco": float(loco[a:b].mean()), "delay": [], "iso": None}
                for h in HS:
                    G = np.zeros(3)
                    first, who = None, None
                    for t in range(len(seg)):
                        G = np.maximum(0.0, G + seg[t])
                        if first is None and (G >= h).any():
                            first, who = t, np.flatnonzero(G >= h)
                    rec["delay"].append(first)
                    if h == HS[-1]:
                        rec["iso"] = None if first is None else bool(list(who) == [j])
                eps[s].append(rec)
    res["episodes"] = eps
    log(f"  fold {test}: kalman v {kp['v']:.4f} q {kp['q']:.4f}; cadence coverage {res['cadence_coverage']:.2f} "
        f"({time.time() - t0:.0f} s)")
    return res


def summarize(results):
    subs = [r["subject"] for r in results]
    hours = sum(r["clean_steps"] for r in results) * x3.HOP / x3.FS / 3600 * 3
    L = [f"X7 PAMAP2 half: task vs physical parity. LOSO {subs}; cached models; {N_SCHED} x 8 mimic episodes of 60 s per "
         f"subject (one silent IMU); syndrome level, c = 1; delays with the CUSUM restarted at onset.", ""]
    L.append(f"{'syndrome':<28}{'L_hat':>8}{'L loco':>8}{'L static':>9}{'clean mean':>11}"
             + "".join(f"{'det h=' + str(round(h, 1)):>11}" for h in HS) + f"{'med delay':>10}{'slope*L':>9}{'C':>7}{'isolate':>9}"
             + "".join(f"{'FA/IMU-h h=' + str(round(h, 1)):>16}" for h in HS))
    stats = {}
    for s in SYN:
        eps = [e for r in results for e in r["episodes"][s]]
        Lh = float(np.mean([e["L"] for e in eps]))
        Ll = float(np.mean([e["L"] for e in eps if e["loco"] >= 0.5] or [np.nan]))
        Ls = float(np.mean([e["L"] for e in eps if e["loco"] < 0.5] or [np.nan]))
        cm = float(np.mean([r["clean"][s]["mean_le"] for r in results]))
        det = [np.mean([e["delay"][k] is not None for e in eps]) for k in range(len(HS))]
        both = [e for e in eps if all(d is not None for d in e["delay"])]
        md = [np.mean([e["delay"][k] for e in both]) for k in range(len(HS))] if both else [np.nan] * 3
        slope, C = (np.polyfit(HS, md, 1) if both else (np.nan, np.nan))
        iso = [e["iso"] for e in eps if e["iso"] is not None]
        fa = [sum(r["clean"][s]["alarms"][k] for r in results) / hours for k in range(len(HS))]
        bound = [3600 / (x3.HOP / x3.FS) * math.exp(-h) for h in HS]
        med = np.median([e["delay"][-1] for e in eps if e["delay"][-1] is not None] or [np.nan])
        stats[s] = dict(L=Lh, md=md, C=C, slopeL=slope * Lh, fa=fa, bound=bound, det=det, med=med)
        L.append(f"{s:<28}{Lh:>8.3f}{Ll:>8.3f}{Ls:>9.3f}{cm:>11.3f}" + "".join(f"{d:>11.2f}" for d in det)
                 + f"{med:>10.1f}{slope * Lh:>9.2f}{C:>7.1f}{(np.mean(iso) if iso else np.nan):>9.2f}"
                 + "".join(f"{f_:>9.1f} ({f_ / b_:4.1f}x)" for f_, b_ in zip(fa, bound)))
    L.append(f"(bound per IMU-hour at h = log 20 / log 100 / log 1000: "
             + " / ".join(f"{3600 / (x3.HOP / x3.FS) * math.exp(-h):.1f}" for h in HS) + f"; {len([e for r in results for e in r['episodes'][SYN[0]]])} episodes; "
             f"clean {hours:.1f} IMU-hours; episodes counted 'loco' if >= 50% of their steps are locomotion)")
    L.append("")
    z, c, k = (stats[s] for s in SYN[:3])
    L.append(f"X7-1 L critic / L z = {c['L'] / z['L'] if z['L'] > 0 else float('nan'):.2f} (registered >= 3)")
    L.append(f"X7-2 median delay at h = log 1000: z {z['med']:.1f} vs critic {c['med']:.1f} steps -> ratio "
             f"{z['med'] / c['med'] if c['med'] else float('nan'):.2f} (registered 2-5)")
    L.append(f"X7-3 critic vs Kalman: L {c['L']:.3f} vs {k['L']:.3f}; detection at log 1000 {c['det'][-1]:.2f} vs {k['det'][-1]:.2f}")
    L.append("X7-4 clean alarm rate / bound at log 1000: " + ", ".join(f"{s} {st['fa'][-1] / st['bound'][-1]:.1f}x" for s, st in stats.items()))
    L.append(f"X7-5 offset C: z {z['C']:.1f} vs critic {c['C']:.1f} steps")
    L.append("")
    L.append("Kalman parameters per fold (v, q robust | plain): " + "; ".join(
        f"{r['subject']}: {r['kalman']['v']:.4f}, {r['kalman']['q']:.4f} | {r['kalman']['v_plain']:.4f}, {r['kalman']['q_plain']:.4f}"
        for r in results)
             + f"; cadence coverage (share of windows with a rhythm) {np.mean([r['cadence_coverage'] for r in results]):.2f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--folds", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x07_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    splits = load_json(x3.PROC / "splits.json")
    if not args.summary:
        raw = x3.load_streams(splits["all_ids"])
        want = [int(x) for x in args.folds.split(",") if x] or None
        for fd in splits["folds"]:
            s = fd["test"][0]
            if want and s not in want:
                continue
            path = OUT / f"fold{s}.json"
            if path.exists():
                continue
            log(f"fold test={s}")
            path.write_text(json.dumps(run_fold(raw, fd, log), default=float))
    results = [json.loads(p.read_text()) for p in sorted(OUT.glob("fold*.json"))]
    if results:
        txt = summarize(results)
        (OUT / "summary.txt").write_text(txt, encoding="utf-8")
        log(txt)


if __name__ == "__main__":
    main()
