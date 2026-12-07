"""X14 (stretch): continuous heart rate on PPG-DaLiA with a robust Kalman decoder (plan §10, X14; lean design
registered 2026-12-07 before any run). CPU only; runs on GitHub Actions with the data downloaded in the runner.

The per-subject files are Python pickles (untrusted input): they are read with a restricted unpickler that allows only
numpy array reconstruction. Run with -I.

Run from the repo root:  python -I caf/exp/x14_dalia.py [--inspect] [--subjects 1,2] [--summary]
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

RAW = ROOT / "data" / "raw" / "ppg_dalia"
OUT = ROOT / "caf" / "results" / "x14"
FS_BVP, FS_ACC, FS_ACT = 64, 32, 4
WIN_S, SHIFT_S = 8.0, 2.0
LO, HI = 40.0, 200.0                       # bpm range of readings and of the outlier law
NFFT = 4096
EXERCISE = (2, 3, 4, 7)                    # stairs, table soccer, cycling, walking
ONSET_S = 60.0
DECODERS = ("Raw", "Kalman", "WoLF (IMQ)", "E6 flat prior", "E6 + quality", "Quality only")


# ------------------------------------------------------------------------------------------- safe loading
class SafeUnpickler(pickle.Unpickler):
    """Only numpy array / dtype / scalar reconstruction is allowed; everything else is refused."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
               ("numpy", "ndarray"), ("numpy", "dtype"),
               ("_codecs", "encode")}                     # Python 3 protocol-2 pickles rebuild bytes this way (pure)

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def subject_files():
    """Compact .npz files (written by --convert) if present, else the original pickles."""
    npz = {int(p.stem[1:]): p for p in sorted(RAW.rglob("S*.npz")) if p.stem[1:].isdigit()}
    return npz or {int(p.stem[1:]): p for p in sorted(RAW.rglob("S*.pkl")) if p.stem[1:].isdigit()}


def convert(src, dst):
    """Pickle (read with the restricted unpickler) -> compact npz with the wrist signals, labels and activity only."""
    s = load(src)
    np.savez_compressed(dst, **s)


def load(path):
    path = Path(path)
    if path.suffix == ".npz":
        d = np.load(path, allow_pickle=False)
        return {k: d[k] for k in ("bvp", "acc", "hr", "act")}
    with open(path, "rb") as f:
        d = SafeUnpickler(f, encoding="latin1").load()

    def k(x, *names):
        for n in names:
            for key in (n, n.encode() if isinstance(n, str) else n):
                if key in x:
                    return x[key]
        raise KeyError(names)
    wrist = k(k(d, "signal"), "wrist")
    return dict(bvp=np.asarray(k(wrist, "BVP"), float).ravel(), acc=np.asarray(k(wrist, "ACC"), float).reshape(-1, 3),
                hr=np.asarray(k(d, "label"), float).ravel(), act=np.asarray(k(d, "activity"), float).ravel())


def describe(path):
    with open(path, "rb") as f:
        d = SafeUnpickler(f, encoding="latin1").load()

    def walk(x, pre=""):
        if isinstance(x, dict):
            for key, v in x.items():
                walk(v, f"{pre}/{key!r}")
        else:
            print(f"  {pre}: {type(x).__name__} {getattr(x, 'shape', '')} {getattr(x, 'dtype', '')}")
    walk(d)


# ----------------------------------------------------------------------------------------- per-window data
SOS = butter(4, [0.5, 4.0], btype="band", fs=FS_BVP, output="sos")


def peak_bpm(x, fs):
    x = (x - x.mean()) * np.hanning(len(x))
    P = np.abs(np.fft.rfft(x, NFFT)) ** 2
    f = np.fft.rfftfreq(NFFT, 1.0 / fs) * 60.0
    band = (f >= LO) & (f <= HI)
    i = np.argmax(np.where(band, P, -1.0))
    return float(f[i]), float(P[i] / (P[band].sum() + 1e-12))


def windows(s):
    """Per label window: reading z, quality features, true HR, activity at the window centre."""
    bvp = sosfiltfilt(SOS, s["bvp"])
    mag = np.linalg.norm(s["acc"], axis=1)
    n = len(s["hr"])
    rows = []
    for w in range(n):
        t0 = w * SHIFT_S
        b = bvp[int(t0 * FS_BVP): int((t0 + WIN_S) * FS_BVP)]
        a = mag[int(t0 * FS_ACC): int((t0 + WIN_S) * FS_ACC)]
        if len(b) < WIN_S * FS_BVP * 0.9 or len(a) < WIN_S * FS_ACC * 0.9:
            rows.append(None)
            continue
        z, sharp = peak_bpm(b, FS_BVP)
        fa, _ = peak_bpm(a, FS_ACC)
        dist = min(abs(z - fa), abs(z - 2 * fa))
        ia = int((t0 + WIN_S / 2) * FS_ACT)
        rows.append(dict(z=z, f=[math.log(a.std() + 1e-6), math.log(dist + 1.0), sharp],
                         act=int(s["act"][min(ia, len(s["act"]) - 1)]), t=t0 + WIN_S / 2))
    keep = [i for i, r in enumerate(rows) if r is not None]
    return dict(z=np.array([rows[i]["z"] for i in keep]), F=np.array([rows[i]["f"] for i in keep]),
                hr=s["hr"][keep], act=np.array([rows[i]["act"] for i in keep]), t=np.array([rows[i]["t"] for i in keep]))


def onset_mask(act, t):
    """Windows whose centre lies in the first ONSET_S seconds of an exercise segment."""
    m = np.zeros(len(act), bool)
    start = None
    for i in range(len(act)):
        new = i == 0 or act[i] != act[i - 1]
        if new:
            start = t[i] if act[i] in EXERCISE else None
        if start is not None and t[i] - start <= ONSET_S:
            m[i] = True
    return m


# ------------------------------------------------------------------------------------------------ decoders
def kalman(z, Q, R, mode, prior=None, pi=None, c=1.0):
    """1-D random walk. mode: 'kf' fixed R; 'wolf' IMQ weight; 'e6' contamination posterior (prior per step);
    'qonly' R / pi."""
    U = 1.0 / (HI - LO)
    m, P = z[0], 25.0
    out = np.empty(len(z))
    for t in range(len(z)):
        P = P + Q
        S = P + R
        r = z[t] - m
        if mode == "kf":
            Reff = R
        elif mode == "wolf":
            w = 1.0 / math.sqrt(1.0 + r * r / (c * c * S))
            Reff = R / max(w * w, 1e-6)
        elif mode == "e6":
            pr = prior[t]
            fc = math.exp(-0.5 * r * r / S) / math.sqrt(2 * math.pi * S)
            p = pr * fc / (pr * fc + (1 - pr) * U)
            Reff = R / max(p, 1e-3)
        elif mode == "qonly":
            Reff = R / max(pi[t], 1e-3)
        else:
            raise ValueError(mode)
        K = P / (P + Reff)
        m, P = m + K * r, (1 - K) * P
        out[t] = m
    return out


def run_subject(test, data):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    trn = [s for s in data if s != test]
    Ftr = np.concatenate([data[s]["F"] for s in trn])
    ytr = np.concatenate([np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0 for s in trn])
    sc = StandardScaler().fit(Ftr)
    clf = LogisticRegression(max_iter=1000).fit(sc.transform(Ftr), ytr)
    dhr = np.concatenate([np.diff(data[s]["hr"]) for s in trn])
    Q = float((1.4826 * np.median(np.abs(dhr - np.median(dhr)))) ** 2) + 1e-3
    res = np.concatenate([(data[s]["z"] - data[s]["hr"])[np.abs(data[s]["z"] - data[s]["hr"]) <= 10.0] for s in trn])
    R = float((1.4826 * np.median(np.abs(res - np.median(res)))) ** 2) + 1e-3
    d = data[test]
    pi = clf.predict_proba(sc.transform(d["F"]))[:, 1]
    base = float(ytr.mean())
    est = {"Raw": d["z"], "Kalman": kalman(d["z"], Q, R, "kf"), "WoLF (IMQ)": kalman(d["z"], Q, R, "wolf"),
           "E6 flat prior": kalman(d["z"], Q, R, "e6", prior=np.full(len(d["z"]), base)),
           "E6 + quality": kalman(d["z"], Q, R, "e6", prior=pi), "Quality only": kalman(d["z"], Q, R, "qonly", pi=pi)}
    on = onset_mask(d["act"], d["t"])
    from sklearn.metrics import roc_auc_score
    above = d["hr"] > np.median(d["hr"])
    return dict(subject=test, n=len(d["z"]), n_onset=int(on.sum()), Q=Q, R=R, clean_rate_train=base,
                mae={k: float(np.mean(np.abs(v - d["hr"]))) for k, v in est.items()},
                mae_onset={k: float(np.mean(np.abs(v - d["hr"])[on])) if on.any() else float("nan") for k, v in est.items()},
                a2_auroc=float(roc_auc_score(above, d["F"][:, 0])) if 0 < above.sum() < len(above) else float("nan"),
                quality_auroc=float(roc_auc_score(np.abs(d["z"] - d["hr"]) <= 10.0, pi)))


def boot_diff(a, b, B=10000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    bs = d[np.random.default_rng(seed).integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def summarize(res):
    L = [f"X14 PPG-DaLiA, LOSO over {len(res)} subjects; 8-s windows, 2-s steps; MAE in bpm = mean over subjects of per-subject MAE."]
    L.append(f"{'decoder':<16}{'MAE all':>10}{'MAE onsets':>12}")
    for k in DECODERS:
        L.append(f"{k:<16}{np.mean([r['mae'][k] for r in res]):>10.2f}{np.nanmean([r['mae_onset'][k] for r in res]):>12.2f}")
    ok = [r for r in res if not math.isnan(r["mae_onset"]["E6 + quality"])]
    d = boot_diff([r["mae_onset"]["E6 + quality"] for r in ok], [r["mae_onset"]["WoLF (IMQ)"] for r in ok])
    L.append("")
    L.append(f"X14-1 onsets, E6 + quality - WoLF: {d[0]:+.2f} bpm [{d[1]:+.2f}, {d[2]:+.2f}] ({len(ok)} subjects, "
             f"{sum(r['n_onset'] for r in ok)} onset windows) -> {'met' if d[2] < 0 else 'not met'}")
    e6 = np.mean([r["mae"]["E6 + quality"] for r in res])
    best = min(np.mean([r["mae"]["Kalman"] for r in res]), np.mean([r["mae"]["WoLF (IMQ)"] for r in res]))
    for ref in ("Kalman", "WoLF (IMQ)", "E6 flat prior"):
        dd = boot_diff([r["mae"]["E6 + quality"] for r in res], [r["mae"][ref] for r in res])
        L.append(f"    all windows, E6 + quality - {ref}: {dd[0]:+.2f} [{dd[1]:+.2f}, {dd[2]:+.2f}]")
    L.append(f"X14-2 overall: E6 + quality {e6:.2f} vs min(Kalman, WoLF) {best:.2f} -> {'met' if e6 <= best else 'not met'}")
    a2 = [r["a2_auroc"] for r in res]
    L.append(f"X14-3 A2: AUROC of log ACC SD for HR above the subject median, median over subjects {np.nanmedian(a2):.3f} "
             f"(range {np.nanmin(a2):.3f}-{np.nanmax(a2):.3f}) -> {'A2 violated (met)' if np.nanmedian(a2) >= 0.6 else 'not met'}")
    L.append(f"quality model AUROC for clean readings (held-out subject): median {np.median([r['quality_auroc'] for r in res]):.3f}; "
             f"training clean rate {np.mean([r['clean_rate_train'] for r in res]):.3f}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--convert", nargs=2, metavar=("SRC_PKL", "DST_NPZ"))
    ap.add_argument("--subjects", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.convert:
        convert(*args.convert)
        return
    if args.inspect:
        files = subject_files()
        print(f"{len(files)} subject files: {sorted(files)}")
        describe(files[min(files)])
        return
    if not args.summary:
        files = subject_files()
        want = [int(x) for x in args.subjects.split(",") if x] or sorted(files)
        t0 = time.time()
        data = {}
        for s in sorted(files):
            data[s] = windows(load(files[s]))
            print(f"  S{s}: {len(data[s]['z'])} windows, raw MAE {np.mean(np.abs(data[s]['z'] - data[s]['hr'])):.2f} bpm "
                  f"({time.time() - t0:.0f} s)", flush=True)
        res = [run_subject(s, data) for s in want]
        (OUT / "results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
    res = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    txt = summarize(res)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
