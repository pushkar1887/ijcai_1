"""X14-R1 (plan, "X14-R1: soft gates and a motion-aware process model", registered 2026-12-07 before any run).

Same data, readings, quality features, LOSO quality model, Q, R and onsets as X14. New decoders:
  E6-t + quality           R / p, p = posterior clean with a Student-t(4) clean law (scale sqrt S), uniform outliers
  E6 x WoLF + quality      R / (max(p, pi) w^2), p = X14's Gaussian E6 posterior, w = WoLF's IMQ weight
  E6-t + quality + motion Q   (primary)  as E6-t, with Q_t = Q (1 + a u_t)
  WoLF + motion Q             (control)  WoLF, with Q_t = Q (1 + a u_t)
u_t = max(0, log ACC SD_t - median of the previous 30 steps); a per LOSO fold from A_GRID by the training subjects'
mean MAE (pi on training subjects is in-sample). X14's WoLF and E6 + quality are recomputed as a check.

Run (GitHub Actions, data cached in the runner):  python -I caf/exp/x14_r1.py [--summary]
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

import x14_dalia as x14  # noqa: E402

OUT = x14.OUT / "r1"
A_GRID = (0, 1, 2, 4, 8, 16, 32, 64)
NU = 4.0
PRIMARY, CONTROL = "E6-t + quality + motion Q", "WoLF + motion Q"
DECODERS = ("Kalman", "WoLF (IMQ)", "E6 + quality", "E6-t + quality", "E6 x WoLF + quality", PRIMARY, CONTROL)
TC = math.lgamma((NU + 1) / 2) - math.lgamma(NU / 2) - 0.5 * math.log(NU * math.pi)


def motion(F0, k=30):
    u = np.zeros(len(F0))
    for t in range(1, len(F0)):
        u[t] = max(0.0, F0[t] - float(np.median(F0[max(0, t - k): t])))
    return u


def tpdf(r, S):
    s = math.sqrt(S)
    return math.exp(TC - 0.5 * (NU + 1) * math.log1p(r * r / (NU * S))) / s


def kf(z, Q, R, mode, pi=None, u=None, a=0.0):
    """Random-walk Kalman. mode: kf | wolf | e6 | e6t | e6w. Q_t = Q (1 + a u_t) when u is given."""
    U = 1.0 / (x14.HI - x14.LO)
    m, P = z[0], 25.0
    out = np.empty(len(z))
    for t in range(len(z)):
        P = P + Q * (1.0 + a * u[t]) if u is not None else P + Q
        S = P + R
        r = z[t] - m
        if mode == "kf":
            Reff = R
        elif mode == "wolf":
            Reff = R * (1.0 + r * r / S)
        elif mode in ("e6", "e6w"):
            fc = math.exp(-0.5 * r * r / S) / math.sqrt(2 * math.pi * S)
            p = pi[t] * fc / (pi[t] * fc + (1 - pi[t]) * U)
            Reff = R / max(p, 1e-3) if mode == "e6" else R * (1.0 + r * r / S) / max(p, pi[t], 1e-3)
        elif mode == "e6t":
            fc = tpdf(r, S)
            p = pi[t] * fc / (pi[t] * fc + (1 - pi[t]) * U)
            Reff = R / max(p, 1e-3)
        else:
            raise ValueError(mode)
        K = P / (P + Reff)
        m, P = m + K * r, (1 - K) * P
        out[t] = m
    return out


def run_fold(test, data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    trn = [s for s in data if s != test]
    Ftr = np.concatenate([data[s]["F"] for s in trn])
    ytr = np.concatenate([np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0 for s in trn])
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(Ftr), ytr)
    dhr = np.concatenate([np.diff(data[s]["hr"]) for s in trn])
    Q = float((1.4826 * np.median(np.abs(dhr - np.median(dhr)))) ** 2) + 1e-3
    res_ = np.concatenate([(data[s]["z"] - data[s]["hr"])[np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0] for s in trn])
    R = float((1.4826 * np.median(np.abs(res_ - np.median(res_)))) ** 2) + 1e-3
    pi = {s: clf.predict_proba(sc.transform(data[s]["F"]))[:, 1] for s in data}            # training subjects: in-sample
    u = {s: motion(data[s]["F"][:, 0]) for s in data}

    def mae(s, est):
        return float(np.mean(np.abs(est - data[s]["hr"])))
    a_hat = {}
    for name, mode in ((PRIMARY, "e6t"), (CONTROL, "wolf")):
        loss = {a: np.mean([mae(s, kf(data[s]["z"], Q, R, mode, pi=pi[s], u=u[s], a=a)) for s in trn]) for a in A_GRID}
        a_hat[name] = min(A_GRID, key=lambda a: (loss[a], a))
    d = data[test]
    est = {"Kalman": kf(d["z"], Q, R, "kf"), "WoLF (IMQ)": kf(d["z"], Q, R, "wolf"),
           "E6 + quality": kf(d["z"], Q, R, "e6", pi=pi[test]), "E6-t + quality": kf(d["z"], Q, R, "e6t", pi=pi[test]),
           "E6 x WoLF + quality": kf(d["z"], Q, R, "e6w", pi=pi[test]),
           PRIMARY: kf(d["z"], Q, R, "e6t", pi=pi[test], u=u[test], a=a_hat[PRIMARY]),
           CONTROL: kf(d["z"], Q, R, "wolf", u=u[test], a=a_hat[CONTROL])}
    on = x14.onset_mask(d["act"], d["t"])
    return dict(subject=test, n=len(d["z"]), n_onset=int(on.sum()), Q=Q, R=R, a=a_hat,
                raw_mae=float(np.mean(np.abs(d["z"] - d["hr"]))),
                mae={k: mae(test, v) for k, v in est.items()},
                mae_onset={k: float(np.mean(np.abs(v - d["hr"])[on])) for k, v in est.items()})


def summarize(res, ref):
    col = lambda k, key="mae": np.array([r[key][k] for r in res])  # noqa: E731
    L = [f"X14-R1 PPG-DaLiA, LOSO over {len(res)} subjects; MAE in bpm = mean over subjects of per-subject MAE; "
         f"onsets as X14 ({sum(r['n_onset'] for r in res)} windows). a per fold from {list(A_GRID)}.",
         f"{'decoder':<28}{'MAE all':>10}{'MAE onsets':>12}"]
    for k in DECODERS:
        L.append(f"{k:<28}{col(k).mean():>10.2f}{col(k, 'mae_onset').mean():>12.2f}")
    L.append("")
    old = {r["subject"]: r for r in ref}
    same = all(abs(r["mae"][k] - old[r["subject"]]["mae"][k]) < 1e-6 for r in res for k in ("WoLF (IMQ)", "E6 + quality", "Kalman"))
    L.append(f"check: Kalman, WoLF and E6 + quality reproduce X14 per subject: {same}")
    d1 = x14.boot_diff(col(PRIMARY, "mae_onset"), col("WoLF (IMQ)", "mae_onset"))
    L.append(f"X14R-1 onsets, primary - WoLF: {d1[0]:+.2f} bpm [{d1[1]:+.2f}, {d1[2]:+.2f}] -> {'met' if d1[2] < 0 else 'not met'}")
    d2 = x14.boot_diff(col(PRIMARY), col("WoLF (IMQ)"))
    L.append(f"X14R-2 all windows, primary - WoLF: {d2[0]:+.2f} [{d2[1]:+.2f}, {d2[2]:+.2f}] -> {'met' if d2[0] <= 0 else 'not met'}")
    s5 = [r for r in res if r["subject"] == 5][0]
    ok3 = col("E6-t + quality").mean() <= col("Kalman").mean() and s5["mae"]["E6-t + quality"] <= s5["raw_mae"]
    L.append(f"X14R-3 E6-t + quality {col('E6-t + quality').mean():.2f} vs Kalman {col('Kalman').mean():.2f}; subject 5 "
             f"{s5['mae']['E6-t + quality']:.1f} vs raw {s5['raw_mae']:.1f} -> {'met' if ok3 else 'not met'}")
    d4 = x14.boot_diff(col(PRIMARY, "mae_onset"), col(CONTROL, "mae_onset"))
    L.append(f"reported: onsets, primary - (WoLF + motion Q): {d4[0]:+.2f} [{d4[1]:+.2f}, {d4[2]:+.2f}]")
    for k in ("E6-t + quality", "E6 x WoLF + quality", CONTROL):
        dd = x14.boot_diff(col(k, "mae_onset"), col("WoLF (IMQ)", "mae_onset"))
        L.append(f"reported: onsets, {k} - WoLF: {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]")
    L.append("a per fold: " + "; ".join(f"{k}: {[r['a'][k] for r in res]}" for k in (PRIMARY, CONTROL)))
    return "\n".join(L)


def posthoc(test, data):
    """Post hoc (not registered): E6-t with a FLAT prior (the training clean rate), to separate the soft t gate from
    the quality prior. Same Q, R and quality model as run_fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    trn = [s for s in data if s != test]
    Ftr = np.concatenate([data[s]["F"] for s in trn])
    ytr = np.concatenate([np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0 for s in trn])
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(Ftr), ytr)
    dhr = np.concatenate([np.diff(data[s]["hr"]) for s in trn])
    Q = float((1.4826 * np.median(np.abs(dhr - np.median(dhr)))) ** 2) + 1e-3
    res_ = np.concatenate([(data[s]["z"] - data[s]["hr"])[np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0] for s in trn])
    R = float((1.4826 * np.median(np.abs(res_ - np.median(res_)))) ** 2) + 1e-3
    d = data[test]
    pi = clf.predict_proba(sc.transform(d["F"]))[:, 1]
    flat = np.full(len(d["z"]), float(ytr.mean()))
    est = {"E6-t flat prior": kf(d["z"], Q, R, "e6t", pi=flat), "E6-t + quality": kf(d["z"], Q, R, "e6t", pi=pi)}
    on = x14.onset_mask(d["act"], d["t"])
    return dict(subject=test, mae={k: float(np.mean(np.abs(v - d["hr"]))) for k, v in est.items()},
                mae_onset={k: float(np.mean(np.abs(v - d["hr"])[on])) for k, v in est.items()})


def summarize_posthoc(ph, res):
    w = {r["subject"]: r for r in res}
    col = lambda k, key="mae": np.array([r[key][k] for r in ph])  # noqa: E731
    wo = lambda key="mae": np.array([w[r["subject"]][key]["WoLF (IMQ)"] for r in ph])  # noqa: E731
    same = all(abs(r["mae"]["E6-t + quality"] - w[r["subject"]]["mae"]["E6-t + quality"]) < 1e-9 for r in ph)
    L = ["X14-R1 post hoc (not registered): E6-t with a flat prior vs with the quality prior.",
         f"check: E6-t + quality reproduces the registered run per subject: {same}",
         f"E6-t flat prior: MAE all {col('E6-t flat prior').mean():.2f}, onsets {col('E6-t flat prior', 'mae_onset').mean():.2f}"]
    for a, b in (("E6-t + quality", "E6-t flat prior"),):
        for key, lab in (("mae", "all windows"), ("mae_onset", "onsets")):
            d = x14.boot_diff(col(a, key), col(b, key))
            L.append(f"{lab}, {a} - {b}: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
    for key, lab in (("mae", "all windows"), ("mae_onset", "onsets")):
        d = x14.boot_diff(col("E6-t flat prior", key), wo(key))
        L.append(f"{lab}, E6-t flat prior - WoLF: {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--posthoc", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.posthoc:
        files = x14.subject_files()
        data = {s: x14.windows(x14.load(files[s])) for s in sorted(files)}
        ph = [posthoc(s, data) for s in sorted(data)]
        (OUT / "posthoc.json").write_text(json.dumps(ph), encoding="utf-8")
        txt = summarize_posthoc(ph, json.loads((OUT / "results.json").read_text(encoding="utf-8")))
        (OUT / "posthoc_flat_prior.txt").write_text(txt, encoding="utf-8")
        print(txt)
        return
    if not args.summary:
        files = x14.subject_files()
        t0 = time.time()
        data = {s: x14.windows(x14.load(files[s])) for s in sorted(files)}
        print(f"loaded {len(data)} subjects ({time.time() - t0:.0f} s)", flush=True)
        res = []
        for s in sorted(data):
            res.append(run_fold(s, data))
            print(f"  S{s}: " + ", ".join(f"{k} {v:.1f}" for k, v in res[-1]["mae"].items()) + f"  a {res[-1]['a']} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        (OUT / "results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    ref = json.loads((x14.OUT / "results.json").read_text(encoding="utf-8"))
    txt = summarize(res, ref)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
