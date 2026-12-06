"""X6-v0 (plan "X6-v0: lean design", registered 2026-12-06): PhysioNet/CinC 2015 false ICU alarms.

Roles = ECG (both leads, one witness: they share electrodes), ABP, PLETH; a missing channel is erased.
Per 4-s window (1-s stride): per-role beat/rhythm features -> per-role heads P(alarm condition present);
physical syndrome = pairwise beat-timing agreement (does each ECG beat produce a pulse 0.05-0.6 s later?),
conformal e-values against the 30-90 s segments of TRAINING records; ERASE decodes the last 60 s before the
alarm; keep the alarm iff P(present) >= tau (TPR >= 0.95 on the validation fold) or the stream is mismatched.
Also an injected isolation test (NSTDB em on ECG; a replayed 'mimic' on one pulse channel).

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x06_cinc.py [--folds 0] [--summary]
(-I: the CinC and NSTDB files are untrusted downloads.)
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
from scipy.signal import butter, find_peaks, sosfiltfilt  # noqa: E402

from caf import pipe  # noqa: E402
from caf.data import cinc2015 as cc  # noqa: E402
from caf.data import nstdb  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import DEFER_AMBIGUOUS, DEFER_INCONSISTENT, DEFER_SENSOR, EMIT, erase_v3  # noqa: E402

RAW, NRAW = ROOT / "data" / "raw" / "cinc2015", ROOT / "data" / "raw" / "nstdb"
PROC, OUT = ROOT / "data" / "proc" / "cinc2015", ROOT / "caf" / "results" / "x06"
FS, WIN, STEP = 250, 4.0, 1.0
CAL, DEC, LAST = (30.0, 90.0), (240.0, 300.0), 16.0
ROLES = ("ECG", "ABP", "PLETH")
TYPES = ("Asystole", "Bradycardia", "Tachycardia", "Ventricular_Tachycardia", "Ventricular_Flutter_Fib")
H = math.log(1000)
A2 = np.array([[0.97, 0.03], [0.03, 0.97]])
GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
# partner beat at t + [lo, hi]; set from ECG->pulse delays on fold-0 TRAINING records' 30-90 s (median ABP 0.36 s,
# PLETH 0.43 s, ABP->PLETH 0.38 s), before any evaluation
LAG = {(0, 1): (0.05, 0.6), (0, 2): (0.10, 0.90), (1, 2): (-0.05, 0.70)}
VARIANTS = ("ERASE v3 (PTT)", "ERASE v3.1 (PTT)", "ERASE v3 (z)")
PAIRS = ((0, 1), (0, 2), (1, 2))
EPS, Q_PTT, P0_PTT = 0.05, 0.005 ** 2, 0.05 ** 2          # v1 (registered): outlier share, drift per beat, initial var
WARM = {CAL: 0.0, DEC: 180.0}                            # Kalman warm-up start per segment (not scored)
SOS_E = butter(3, [0.5, 40.0], btype="band", fs=FS, output="sos")
SOS_P = butter(3, [0.5, 8.0], btype="band", fs=FS, output="sos")
NAN = float("nan")


# ------------------------------------------------------------------------------------- signals -> windows
def _filt(x, sos):
    nan = np.isnan(x)
    if nan.all():
        return np.zeros_like(x, dtype=np.float32), nan
    z = np.where(nan, np.nanmedian(x), x)
    return sosfiltfilt(sos, z - z.mean()).astype(np.float32), nan


def _ecg_beats(y):
    from wfdb import processing
    if y.std() < 1e-6:
        return np.array([])
    try:
        return np.asarray(processing.xqrs_detect(y.astype(float), fs=FS, verbose=False), float) / FS
    except Exception:
        return np.array([])


def _pulse_beats(y, ref):
    if ref <= 0:
        return np.array([])
    pk, _ = find_peaks(y, distance=int(0.33 * FS), prominence=0.3 * ref)
    return pk / FS


def _ref(y, t1):
    seg = y[: int(t1 * FS)]
    return float(np.percentile(seg, 95) - np.percentile(seg, 5)) if len(seg) else 0.0


def prepare(raw):
    """raw: {'ecg': [x1, x2], 'ABP': x | None, 'PLETH': x | None} (raw arrays at FS). Filtered signals, NaN masks,
    amplitude references (from 0-240 s, i.e. before the decision segment) and beat times per channel."""
    ch = {}
    for k, x in enumerate(raw["ecg"][:2]):
        y, nan = _filt(x, SOS_E)
        ch[f"ecg{k}"] = dict(y=y, nan=nan, ref=_ref(y, DEC[0]), beats=_ecg_beats(y))
    for r in ("ABP", "PLETH"):
        if raw.get(r) is None:
            continue
        y, nan = _filt(raw[r], SOS_P)
        ref = _ref(y, DEC[0])
        ch[r] = dict(y=y, nan=nan, ref=ref, beats=_pulse_beats(y, ref))
    return ch


def _bfeat(b, t0, t1):
    bb = b[(b >= t0) & (b < t1)]
    n = len(bb)
    if n >= 2:
        rr = np.diff(bb)
        hr, cv = 60.0 / np.median(rr), float(rr.std() / rr.mean())
    else:
        hr, cv = 0.0, 0.0
    return [float(n), hr, cv, float(np.diff(np.r_[t0, bb, t1]).max())], bb


def _pairs(a, b, lo, hi):
    """Greedy ONE-TO-ONE matching: each beat t of a (in order) takes the first unused beat of b in [t+lo, t+hi].
    (A many-to-one count lets a fast noisy ECG 'match' a slow pulse by chance.)"""
    used, n, j0 = np.zeros(len(b), bool), 0, 0
    for t in a:
        while j0 < len(b) and b[j0] < t + lo:
            j0 += 1
        j = j0
        while j < len(b) and b[j] <= t + hi:
            if not used[j]:
                used[j] = True
                n += 1
                break
            j += 1
    return n


def agreement(bm, bj, t0, t1, lo, hi):
    """Symmetric one-to-one matched fraction 2 n_match / (n_m + n_j) of the beats in [t0, t1) (partners searched
    just outside the window too, so edges do not lose matches). Both silent = agreement 1."""
    mw = bm[(bm >= t0) & (bm < t1)]
    nj = int(((bj >= t0) & (bj < t1)).sum())
    if len(mw) + nj == 0:
        return 1.0
    jx = bj[(bj >= t0 + lo) & (bj < t1 + hi)]
    return min(1.0, 2.0 * _pairs(mw, jx, lo, hi) / (len(mw) + nj))


def windows(ch, seg):
    """Per window (end t in seg) and role: head features, erased / flat flags and pairwise suspicion (T, 3, 3)."""
    ends = np.arange(seg[0] + WIN, seg[1] + 1e-9, STEP)
    T = len(ends)
    fe = np.full((T, 10), np.nan)                                       # ECG: 2 leads x [n, hr, cv, gap, amp]
    fp = {r: np.full((T, 5), np.nan) for r in ("ABP", "PLETH")}
    erased, flat = np.ones((T, 3), bool), np.zeros((T, 3), bool)
    beats = [[None] * T for _ in range(3)]
    for i, t in enumerate(ends):
        t0, a, b = t - WIN, int((t - WIN) * FS), int(t * FS)
        # ECG: features of both leads; beats of the more regular lead (lower RR CV among leads with >= 3 beats)
        best, keyb = None, None
        oks = []
        for k in (0, 1):
            c = ch.get(f"ecg{k}")
            if c is None:
                continue
            f, bb = _bfeat(c["beats"], t0, t)
            seg_y = c["y"][a:b]
            amp = float(np.percentile(seg_y, 95) - np.percentile(seg_y, 5)) / max(c["ref"], 1e-9)
            fe[i, 5 * k: 5 * k + 5] = f + [amp]
            ok = c["nan"][a:b].mean() <= 0.2
            oks.append(ok)
            isflat = seg_y.std() < 0.02 * max(c["ref"], 1e-9)
            score = (0 if (ok and not isflat) else 2, 1 if f[0] < 3 else 0, f[2])
            if best is None or score < best:
                best, keyb = score, k
        if oks and any(oks):
            erased[i, 0] = False
            flat[i, 0] = best[0] == 2 or False
            beats[0][i] = ch[f"ecg{keyb}"]["beats"]
        for j, r in ((1, "ABP"), (2, "PLETH")):
            c = ch.get(r)
            if c is None:
                continue
            f, bb = _bfeat(c["beats"], t0, t)
            seg_y = c["y"][a:b]
            fp[r][i] = f + [float(np.percentile(seg_y, 95) - np.percentile(seg_y, 5)) / max(c["ref"], 1e-9)]
            erased[i, j] = c["nan"][a:b].mean() > 0.2
            flat[i, j] = seg_y.std() < 0.02 * max(c["ref"], 1e-9)
            beats[j][i] = c["beats"]
    sus = np.full((T, 3, 3), np.nan)
    for (m, j), (lo, hi) in LAG.items():
        for i, t in enumerate(ends):
            if erased[i, m] or erased[i, j]:
                continue
            u = 1.0 - agreement(beats[m][i], beats[j][i], t - WIN, t, lo, hi)
            sus[i, m, j] = sus[i, j, m] = u
    return dict(ends=ends, fe=fe, fp=fp, erased=erased, flagged=erased | flat, sus=sus)


# ------------------------------------------------------------------- v1: pulse-transit-time (PTT) syndrome
def _irregularity(b, t0, t1):
    bb = b[(b >= t0) & (b < t1)]
    if len(bb) < 4:
        return 9.0
    rr = np.diff(bb)
    return float(np.subtract(*np.percentile(rr, [75, 25])) / np.median(rr))


def role_beats(B, seg):
    """Beat times per role for a segment: ECG = the more regular lead over the segment (plus warm-up); None if missing."""
    leads = [B[k] for k in ("ecg0", "ecg1") if k in B]
    ecg = min(leads, key=lambda b: _irregularity(b, WARM[seg], seg[1])) if leads else None
    return [ecg, B.get("ABP"), B.get("PLETH")]


def _delays(src, dst, lo, hi, t0, t1):
    """(source time, delay) for each source beat in [t0, t1) with its first unused partner in [t + lo, t + hi]."""
    out, used = [], np.zeros(len(dst), bool)
    for t in src[(src >= t0) & (src < t1)]:
        j = int(np.searchsorted(dst, t + lo))
        while j < len(dst) and dst[j] <= t + hi:
            if not used[j]:
                used[j] = True
                out.append((t, dst[j] - t))
                break
            j += 1
    return out


SD_OWN = 0.05                                             # own-rhythm alternative: sd of the next-beat prediction (s)


def _npdf(x, mu, var):
    return math.exp(-0.5 * (x - mu) ** 2 / var) / math.sqrt(2 * math.pi * var)


def ptt_loge(src, dst, lo, hi, seg, v):
    """Per 1-s step log e of one pair (T,). Null f0: the partner beat follows the source after a transit time that is a
    contaminated-Gaussian random walk (Kalman). Alternative g (T3's own-past): the partner beat follows the partner's OWN
    rhythm (previous partner beat + its RR estimate). e = g / f0 with g known from the past: E_f0[e] = int g <= 1."""
    ends = np.arange(seg[0] + WIN, seg[1] + 1e-9, STEP)
    if src is None or dst is None or len(src) < 2 or len(dst) < 2:
        return None
    out = np.zeros(len(ends))
    U = 1.0 / (hi - lo)
    m = P = None
    miss = []
    prev, rr_hat = None, None
    for t, d in _delays(src, dst, lo, hi, WARM[seg], seg[1]):
        td = t + d
        if m is None:
            m, P, prev = d, P0_PTT, td
            continue
        P = P + Q_PTT
        S = P + v
        f0 = (1 - EPS) * _npdf(d, m, S) + EPS * U
        le = 0.0
        if rr_hat is not None and td - prev <= 1.6 * rr_hat:
            g = (1 - EPS) * _npdf(td, prev + rr_hat, SD_OWN ** 2) + EPS * U
            le = math.log(g) - math.log(f0)
        rr = td - prev
        if rr_hat is None:
            rr_hat = rr
        elif 0.6 * rr_hat <= rr <= 1.6 * rr_hat:
            rr_hat = 0.7 * rr_hat + 0.3 * rr
        prev = td
        k = int(np.searchsorted(ends, t, side="left"))
        if k < len(ends) and ends[k] - t < STEP:
            out[k] += le
        if abs(d - m) < 4 * math.sqrt(S):
            K = P / S
            m, P = m + K * (d - m), (1 - K) * P
            miss = []
        else:
            miss.append(d)
            if len(miss) >= 5:                                   # re-lock after 5 consecutive outliers
                m, P, miss = float(np.median(miss)), P0_PTT, []
    return out


def ptt_pairs(beats, seg, model, erased):
    """(T, 3, 3) symmetric pairwise log e (NaN where a role is missing or erased at that step)."""
    T = len(np.arange(seg[0] + WIN, seg[1] + 1e-9, STEP))
    out = np.full((T, 3, 3), np.nan)
    for (m, j) in PAIRS:
        lo, hi = LAG[(m, j)]
        le = ptt_loge(beats[m], beats[j], lo, hi, seg, model["v_ptt"][(m, j)])
        if le is None:
            continue
        le = np.where(erased[:, m] | erased[:, j], np.nan, le)
        out[:, m, j] = out[:, j, m] = le
    return out


def fit_ptt_v(train, BEATS):
    """Measurement variance per pair from successive delay differences on TRAINING records' 30-90 s (IQR)."""
    v = {}
    for (m, j) in PAIRS:
        dd = []
        for r in train:
            b = role_beats(BEATS[r], CAL)
            if b[m] is None or b[j] is None:
                continue
            d = np.array([x[1] for x in _delays(b[m], b[j], *LAG[(m, j)], CAL[0], CAL[1])])
            if len(d) > 3:
                dd.append(np.diff(d))
        dd = np.concatenate(dd)
        sd = float(np.subtract(*np.percentile(dd, [75, 25]))) / 1.349
        v[(m, j)] = max(sd ** 2 / 2.0, 0.004 ** 2)
    return v


def extract_beats(index, log):
    path = PROC / "x06_beats.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())                       # our own derived cache (trusted)
    t0, out = time.time(), {}
    for k, rec in enumerate(index):
        ch = prepare(load_raw(rec["record"]))
        out[rec["record"]] = {n: c["beats"] for n, c in ch.items()}
        if k % 150 == 0:
            log(f"  beats {k}/{len(index)} ({time.time() - t0:.0f} s)")
    path.write_bytes(pickle.dumps(out))
    return out


def load_raw(name):
    r = cc.load_record(RAW, name)
    return {"ecg": list(r["ecg"].values()), "ABP": r["pulse"].get("ABP"), "PLETH": r["pulse"].get("PLETH")}


def extract_all(index, log):
    path = PROC / "x06_windows.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())                       # our own derived cache (trusted)
    t0, out = time.time(), {}
    for k, rec in enumerate(index):
        ch = prepare(load_raw(rec["record"]))
        out[rec["record"]] = {"cal": windows(ch, CAL), "dec": windows(ch, DEC)}
        if k % 100 == 0:
            log(f"  extracted {k}/{len(index)} ({time.time() - t0:.0f} s)")
    path.write_bytes(pickle.dumps(out))
    return out


# --------------------------------------------------------------------------------------------- the model
def head_X(w, role, tcode):
    oh = np.zeros((len(w["ends"]), len(TYPES)))
    oh[:, tcode] = 1.0
    f = w["fe"] if role == 0 else w["fp"][ROLES[role]]
    return np.hstack([f, oh])


def head_data(ids, W, meta, role):
    X, y = [], []
    for r in ids:
        tc, truth = meta[r]
        for seg, lab, sl in (("dec", truth, None), ("cal", 0, slice(None, None, 4))):
            w = W[r][seg]
            ok = ~w["flagged"][:, role]
            if seg == "dec":
                ok &= w["ends"] > DEC[1] - LAST
            else:
                keep = np.zeros(len(ok), bool)
                keep[sl] = True
                ok &= keep
            if ok.any():
                X.append(head_X(w, role, tc)[ok])
                y.append(np.full(ok.sum(), lab))
    return (np.vstack(X), np.concatenate(y)) if X else (None, None)


def fit_temperature(p, y):
    lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    best = (1e18, 1.0)
    for T in np.linspace(0.5, 5.0, 46):
        q = 1 / (1 + np.exp(-lg / T))
        nll = -np.mean(y * np.log(np.clip(q, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - q, 1e-9, 1)))
        best = min(best, (nll, T))
    return best[1]


def fit_model(train, val, W, meta, log):
    from sklearn.ensemble import HistGradientBoostingClassifier
    model = {"heads": {}, "temps": {}}
    for role in range(3):
        X, y = head_data(train, W, meta, role)
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X, y)
        Xv, yv = head_data(val, W, meta, role)
        T = fit_temperature(clf.predict_proba(Xv)[:, 1], yv) if Xv is not None else 1.0
        model["heads"][role], model["temps"][role] = clf, T
    # per-type class base rates of the head-training windows (prior and scaling)
    nu = np.zeros((len(TYPES), 2))
    for r in train:
        tc, truth = meta[r]
        nu[tc, truth] += 13                                   # 13 decision windows in the last 16 s
        nu[tc, 0] += 14                                       # 57 calibration windows, every 4th
    model["nu"] = (nu + 1) / (nu + 1).sum(1, keepdims=True)
    # conformal tables from TRAINING records' 30-90 s segments
    cal = {p: [] for p in LAG}
    zc, seqs = [], []
    for r in train:
        w = W[r]["cal"]
        for p in LAG:
            v = w["sus"][:, p[0], p[1]]
            cal[p].append(v[~np.isnan(v)])
        s = scaled(model, w, meta[r][0])
        zr = pipe.z_raw_loge(s, A2, model["nu"][meta[r][0]])
        zr[w["erased"]] = np.nan
        zc.append(zr)
    model["cal_sus"] = {p: np.concatenate(v) for p, v in cal.items()}
    model["cal_z"] = np.vstack(zc)
    # tempering from the in-order calibration sequences
    le_b, le_z = [], []
    for r in train[:150]:
        w = W[r]["cal"]
        le_b.append(np.nan_to_num(np.nanmin(np.where(np.isnan(beat_loge(model, w, 1.0, temper=False)), np.inf,
                                                     beat_loge(model, w, 1.0, temper=False)), -1), posinf=0.0))
        le_z.append(np.nan_to_num(z_loge(model, w, meta[r][0], temper=False)))
    model["temper_beat"] = pipe.temper_factor(np.vstack(le_b))
    model["temper_z"] = pipe.temper_factor(np.vstack(le_z))
    log(f"  heads T {[round(model['temps'][r], 2) for r in range(3)]}; temper beat {np.round(model['temper_beat'], 3).tolist()} "
        f"z {np.round(model['temper_z'], 3).tolist()}")
    return model


def scaled(model, w, tc):
    T = len(w["ends"])
    s = np.ones((T, 3, 2))
    for role in range(3):
        ok = ~w["erased"][:, role]
        if not ok.any():
            continue
        p = model["heads"][role].predict_proba(head_X(w, role, tc)[ok])[:, 1]
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)) / model["temps"][role]
        q = 1 / (1 + np.exp(-lg))
        q = np.clip(q, 1e-4, 1 - 1e-4)
        s[ok, role] = np.stack([1 - q, q], -1) / model["nu"][tc]
    return s


def beat_loge(model, w, c, temper=True):
    """Pairwise conformal log e-values (T, 3, 3) of the beat-timing suspicion, one table per unordered pair."""
    out = np.full(w["sus"].shape, np.nan)
    for k, (m, j) in enumerate(LAG):
        v = w["sus"][:, m, j]
        ok = ~np.isnan(v)
        if ok.any() and len(model["cal_sus"][(m, j)]):
            le = pipe.conformal_loge(v[ok][:, None], model["cal_sus"][(m, j)][:, None], seed=7 + k)[:, 0]
            if temper:
                le = le * model["temper_beat"][0] * c
            out[ok, m, j] = out[ok, j, m] = le
    return out


def z_loge(model, w, tc, c=1.0, temper=True):
    s = scaled(model, w, tc)
    zr = pipe.z_raw_loge(s, A2, model["nu"][tc])
    out = np.zeros(zr.shape)
    for m in range(3):
        cm = model["cal_z"][:, m]
        cm = cm[~np.isnan(cm)]
        ok = ~w["erased"][:, m]
        if ok.any() and len(cm):
            out[ok, m] = pipe.conformal_loge(zr[ok, m][:, None], cm[:, None], seed=11 + m)[:, 0]
    if temper:
        out = out * model["temper_z"][0] * c
    return out


def decode(model, w, tc, variant, c):
    s = scaled(model, w, tc)
    nu = model["nu"][tc]
    fl = w["flagged"].astype(float)
    if variant == "Flags-only fused":
        return {"belief": hmm.forward(np.prod((1 - fl[..., None]) * s + fl[..., None], 1), A2, nu)}
    kw = dict(pi_exo=fl[None], use_z=False)
    if variant in ("ERASE v3 (PTT)", "ERASE v3.1 (PTT)"):
        kw.update(pair_loge=(c * w["ptt"])[None], explain_away=variant.startswith("ERASE v3.1"))
    else:
        zl = z_loge(model, w, tc, c)
        kw.update(use_z=True, z_loge_fn=lambda le, t: zl[t][None])
    o = erase_v3(s[None], A2, H, prior=nu, alpha=pipe.ALPHA, beta=pipe.BETA, **kw)
    return {k: o[k][0] for k in ("belief", "pi", "Gamma")}


def decision(o, w, tau):
    """E7 at alarm time. Returns (keep, code, suspects)."""
    present = o["belief"][-1, 1]
    if "pi" not in o:
        return present >= tau, (EMIT if present >= tau else EMIT), []
    avail = ~w["erased"][-1]
    pi = o["pi"]
    if avail.sum() >= 3 and ((pi[:, avail] >= 0.5).all(1).mean() >= 0.5):     # amended: M_avail >= 3 only
        return True, DEFER_AMBIGUOUS, []
    sus = [ROLES[m] for m in range(3) if avail[m] and pi[-1, m] >= 0.5]
    if present >= tau:
        return True, EMIT, sus
    if len(sus) == 1 and avail.sum() >= 3:
        return False, DEFER_SENSOR, sus
    return False, (DEFER_INCONSISTENT if sus else EMIT), sus


def sqi_rule(w, tc):
    """Suppress iff some pulse channel in the last 16 s has >= 4 beats, RR CV < 0.2 and HR outside the alarm's range."""
    last = w["ends"][-1]
    sel = np.isin(np.round(w["ends"], 6), np.round([last - 12, last - 8, last - 4, last], 6))   # 4 disjoint windows = 16 s
    for r in ("ABP", "PLETH"):
        f = w["fp"][r][sel]
        if np.isnan(f[:, 0]).any():
            continue
        n16 = f[:, 0].sum()
        good = f[:, 0] >= 2
        if n16 < 4 or not good.any():
            continue
        hr, cv = float(f[good, 1].mean()), float(f[good, 2].mean())
        if cv < 0.2 and ((tc in (0, 1) and hr >= 45) or (tc >= 2 and hr <= 130)):
            return False
    return True


# ------------------------------------------------------------------------------------------- the fold
def choose_c(model, W, meta, val, variant):
    """Largest c whose pooled alarm rate on the VALIDATION records' 30-90 s segments is <= e^-h per sensor-step."""
    for c in GRID:
        ev = steps = 0
        for r in val:
            w = W[r]["cal"]
            o = decode(model, w, meta[r][0], variant, c)
            ev += int((o["Gamma"] >= H).sum())
            steps += int((~w["erased"]).sum())
        if ev / max(steps, 1) <= math.exp(-H):
            return c
    return GRID[-1]


def choose_tau(probs, truth):
    """Largest tau with TPR >= 0.95 on the validation fold (keep iff P >= tau)."""
    p = np.asarray(probs)[np.asarray(truth) == 1]
    if not len(p):
        return 0.5
    return float(np.sort(p)[int(math.floor(0.05 * len(p)))])


def run_fold(k, fd, W, meta, noise, BEATS, log):
    t0 = time.time()
    model = fit_model(fd["train"], fd["val"], W, meta, log)
    model["v_ptt"] = fit_ptt_v(fd["train"], BEATS)
    log(f"  PTT measurement sd (ms) per pair: {({f'{ROLES[a]}-{ROLES[b]}': round(1000 * math.sqrt(v), 1) for (a, b), v in model['v_ptt'].items()})}")
    for r in list(fd["val"]) + list(fd["test"]):
        for seg in (CAL, DEC):
            w = W[r]["cal" if seg == CAL else "dec"]
            w["ptt"] = ptt_pairs(role_beats(BEATS[r], seg), seg, model, w["erased"])
    res = {"fold": k, "c": {}, "tau": {}, "records": {}, "inject": [], "v_ptt": {f"{a}{b}": v for (a, b), v in model["v_ptt"].items()},
           "clean_val_mean_le": {}}
    for (a, b) in PAIRS:                                   # self-check: mean log e on clean validation segments (<= 0)
        x = np.concatenate([W[r]["cal"]["ptt"][:, a, b] for r in fd["val"]])
        res["clean_val_mean_le"][f"{ROLES[a]}-{ROLES[b]}"] = float(np.nanmean(x)) if np.isfinite(x).any() else NAN
    methods = ("Flags-only fused",) + VARIANTS
    for v in methods:
        c = 1.0 if v == "Flags-only fused" else choose_c(model, W, meta, fd["val"], v)
        pv = [decode(model, W[r]["dec"], meta[r][0], v, c)["belief"][-1, 1] for r in fd["val"]]
        res["c"][v], res["tau"][v] = c, choose_tau(pv, [meta[r][1] for r in fd["val"]])
    log(f"  c* {res['c']}  tau {({k_: round(v_, 3) for k_, v_ in res['tau'].items()})}")
    for r in fd["test"]:
        tc, truth = meta[r]
        w = W[r]["dec"]
        row = {"type": TYPES[tc], "truth": truth, "M": int((~w["erased"][-1]).sum()),
               "n_pulse": int(sum(~w["erased"][-1, 1:])), "sqi_keep": bool(sqi_rule(w, tc))}
        for v in methods:
            o = decode(model, w, tc, v, res["c"][v])
            keep, code, sus = decision(o, w, res["tau"][v])
            row[v] = {"p": float(o["belief"][-1, 1]), "keep": bool(keep), "code": int(code), "suspects": sus}
        res["records"][r] = row
    # injected isolation test on test records (known faulty role), 30-90 s segment, fault in the last 20 s
    rng = np.random.default_rng(600 + k)
    for r in fd["test"]:
        raw = load_raw(r)
        for role in range(3):
            if role > 0 and raw[ROLES[role]] is None:
                continue
            rr = {"ecg": [x.copy() for x in raw["ecg"]], "ABP": None if raw["ABP"] is None else raw["ABP"].copy(),
                  "PLETH": None if raw["PLETH"] is None else raw["PLETH"].copy()}
            a, b = int(70 * FS), int(90 * FS)
            if role == 0:                                   # NSTDB electrode motion at 0 dB on both leads
                st = int(rng.integers(0, len(noise) - (b - a)))
                nz = noise[st: st + (b - a)]
                for x in rr["ecg"]:
                    ps = np.nanvar(x[int(30 * FS): a])
                    x[a:b] = x[a:b] + nz * math.sqrt(ps / max(nz.var(), 1e-12))
            else:                                           # mimic: the role's own 0-20 s replayed at 70-90 s
                x = rr[ROLES[role]]
                x[a:b] = x[0: b - a]
            chi = prepare(rr)
            w = windows(chi, CAL)
            w["ptt"] = ptt_pairs(role_beats({n: c["beats"] for n, c in chi.items()}, CAL), CAL, model, w["erased"])
            for v in VARIANTS:
                o = decode(model, w, meta[r][0], v, res["c"][v])
                avail = ~w["erased"][-1]
                sus = [m for m in range(3) if avail[m] and o["pi"][-1, m] >= 0.5]
                res["inject"].append({"record": r, "role": ROLES[role], "M": int(avail.sum()), "variant": v,
                                      "isolated": sus == [role], "wrong": len(sus) == 1 and sus != [role],
                                      "multiple": len(sus) >= 2, "missed": len(sus) == 0,
                                      "suspects": [ROLES[m] for m in sus]})
    log(f"  fold {k} done ({time.time() - t0:.0f} s)")
    return res


# ------------------------------------------------------------------------------------------- summary
def score(rows, keep_fn):
    tp = sum(1 for r in rows if r["truth"] == 1 and keep_fn(r))
    fn = sum(1 for r in rows if r["truth"] == 1 and not keep_fn(r))
    tn = sum(1 for r in rows if r["truth"] == 0 and not keep_fn(r))
    fp = sum(1 for r in rows if r["truth"] == 0 and keep_fn(r))
    tpr = tp / max(tp + fn, 1)
    tnr = tn / max(tn + fp, 1)
    sc = 100.0 * (tp + tn) / max(tp + tn + fp + 5 * fn, 1)
    return tpr, tnr, sc, tp + fn, tn + fp


def summarize(results):
    rows = [dict(r, record=k) for res in results for k, r in res["records"].items()]
    methods = ("Monitor (keep all)", "SQI rule", "Flags-only fused") + VARIANTS
    fn = {"Monitor (keep all)": lambda r: True, "SQI rule": lambda r: r["sqi_keep"]}
    for v in methods[2:]:
        fn[v] = (lambda v_: (lambda r: r[v_]["keep"]))(v)
    L = [f"X6-v1 (PTT syndrome) CinC 2015, {len(rows)} test records over {len(results)} folds (split by record; no patient IDs). "
         f"Keep alarm iff P(present) >= tau (TPR >= 0.95 on val) or mismatch (M >= 3). c* per fold: "
         + "; ".join(f"{v}: {[res['c'][v] for res in results]}" for v in VARIANTS), ""]
    L.append(f"{'method':<22}{'TPR':>7}{'TNR':>7}{'score':>8}   per alarm type TNR (TPR)")
    for m in methods:
        tpr, tnr, sc, npos, nneg = score(rows, fn[m])
        per = []
        for t in TYPES:
            rt = [r for r in rows if r["type"] == t]
            a, b, _, p_, n_ = score(rt, fn[m])
            per.append(f"{t[:6]} {b:.2f} ({a:.2f})")
        L.append(f"{m:<22}{tpr:>7.3f}{tnr:>7.3f}{sc:>8.1f}   " + "  ".join(per))
    L.append(f"(positives {npos}, negatives {nneg})")
    L.append("")
    for v in VARIANTS:
        fa = [r for r in rows if r["truth"] == 0 and not r[v]["keep"]]
        L.append(f"{v}: suppressed false alarms {len(fa)}")
        for npulse in (2, 1):
            g = [r for r in fa if r["n_pulse"] == npulse]
            one = [r for r in g if len(r[v]["suspects"]) == 1]
            L.append(f"   {npulse}-pulse records: {len(g)} suppressed; exactly one role suspect {len(one) / max(len(g), 1):.2f}; "
                     f"codes " + str({c: sum(1 for r in g if r[v]["code"] == c) for c in (EMIT, DEFER_SENSOR, DEFER_INCONSISTENT)}))
        named = [r[v]["suspects"][0] for r in fa if len(r[v]["suspects"]) == 1]
        L.append(f"   named causes: {({x: named.count(x) for x in ROLES})}; ECG share {named.count('ECG') / max(len(named), 1):.2f}")
        kept_amb = sum(1 for r in rows if r[v]["code"] == DEFER_AMBIGUOUS)
        L.append(f"   DEFER-AMBIGUOUS (mismatch, alarm kept): {kept_amb} records")
    L.append("")
    L.append("PTT self-check per fold: measurement sd (ms) and mean log e per step on the clean VALIDATION 30-90 s "
             "segments (should be <= 0):")
    for res in results:
        if "v_ptt" in res:
            L.append(f"   fold {res['fold']}: sd " + ", ".join(f"{k} {1000 * math.sqrt(v):.1f}" for k, v in res["v_ptt"].items())
                     + " | mean log e " + ", ".join(f"{k} {v:+.3f}" for k, v in res["clean_val_mean_le"].items()))
    L.append("")
    L.append("Injected isolation test (fault in the last 20 s of the 30-90 s segment; outcome at the last step):")
    inj = [x for res in results for x in res["inject"]]
    for v in VARIANTS:
        for M in (3, 2):
            for role in ROLES:
                g = [x for x in inj if x["variant"] == v and x["M"] == M and x["role"] == role]
                if not g:
                    continue
                L.append(f"   {v:<20} M={M} fault on {role:<5} n={len(g):>4}  " + "  ".join(
                    f"{k} {np.mean([x[k] for x in g]):.2f}" for k in ("isolated", "wrong", "multiple", "missed")))
            g = [x for x in inj if x["variant"] == v and x["M"] == M]
            if g:
                L.append(f"   {v:<20} M={M} all faults n={len(g):>4}  " + "  ".join(
                    f"{k} {np.mean([x[k] for x in g]):.2f}" for k in ("isolated", "wrong", "multiple", "missed")))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "x06_log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    index = json.loads((PROC / "index.json").read_text())
    meta = {r["record"]: (TYPES.index(r["alarm"]), int(r["true_alarm"])) for r in index}
    splits = json.loads((PROC / "splits.json").read_text())
    if not args.summary:
        W = extract_all(index, log)
        BEATS = extract_beats(index, log)
        noise = nstdb.load_noise(NRAW)["em"]
        want = [int(x) for x in args.folds.split(",") if x] or None
        for k, fd in enumerate(splits["folds"]):
            if want is not None and k not in want:
                continue
            path = OUT / f"fold{k}.json"
            if path.exists():
                log(f"skip {path.name}")
                continue
            log(f"fold {k}: train {len(fd['train'])} val {len(fd['val'])} test {len(fd['test'])}")
            path.write_text(json.dumps(run_fold(k, fd, W, meta, noise, BEATS, log), default=float))
    results = [json.loads(p.read_text()) for p in sorted(OUT.glob("fold*.json"))]
    if results:
        txt = summarize(results)
        (OUT / "summary.txt").write_text(txt, encoding="utf-8")
        log(txt)


if __name__ == "__main__":
    main()
