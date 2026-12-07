"""Shared real-data pipeline (X2 part 2, X3-X5): windows, exogenous checks, scoring, calibration, all
decoders, and metrics. The same code runs on the synthetic raw streams of X2 and on PAMAP2.

A *stream* is one subject's recording: X (T, M, C) normalised samples, y (T,) labels (-1 = unknown).
Windows: (n, M, C, win) with stride hop; the decoder runs on the window sequence (one step per window).
"""
from __future__ import annotations

import math

import numpy as np

from caf.data import inject
from caf.decode import hmm
from caf.decode.erase import erase_v3, scaled_likelihood

ALPHA, BETA = 0.01, 0.05          # a priori burst prior for every real-data run (declared before X3)
KAPPA = 0.5                       # conformal calibrator e = kappa p^(kappa - 1)


# ------------------------------------------------------------------------------------------- windows
def window_labels(y, starts, win, purity=0.8):
    labs = np.full(len(starts), -1, np.int16)
    for i, s in enumerate(starts):
        seg = y[s:s + win]
        seg = seg[seg >= 0]
        if len(seg):
            vals, cnt = np.unique(seg, return_counts=True)
            if cnt.max() >= purity * win:
                labs[i] = vals[cnt.argmax()]
    return labs


def make_windows(X, win, hop):
    """X (T, M, C) -> W (n, M, C, win) float32 with NaN zero-filled, nanfrac (n, M), starts (n,)."""
    T = len(X)
    starts = np.arange(0, T - win + 1, hop)
    idx = starts[:, None] + np.arange(win)[None]
    W = np.transpose(X[idx], (0, 2, 3, 1))                 # (n, M, C, win)
    nanfrac = np.isnan(W).any(2).mean(-1)
    W = np.nan_to_num(W, nan=0.0).astype(np.float32)
    return W, nanfrac, starts


def window_mask(mask, starts, win, thr=0.5):
    """Sample-level fault mask (T, M) -> window-level (n, M): faulty if >= thr of the window is."""
    cs = np.vstack([np.zeros((1, mask.shape[1])), np.cumsum(mask, 0)])
    frac = (cs[starts + win] - cs[starts]) / win
    return frac >= thr


def exo_flags(W, nanfrac, flat_sd=1e-3, clip_frac=0.1):
    """Exogenous checks per window and sensor (label-free, hand-set): availability (> 20% missing),
    flatline (every signal's SD below flat_sd in normalised units) and clipping (some signal sits at its
    window max or min for >= clip_frac of the samples). Returns (erased, flagged) bool (n, M)."""
    erased = nanfrac > 0.2
    sd = W.std(-1)                                          # (n, M, C)
    flat = (sd < flat_sd).all(-1)
    mx, mn = W.max(-1, keepdims=True), W.min(-1, keepdims=True)
    at_rail = np.maximum((W >= mx - 1e-6).mean(-1), (W <= mn + 1e-6).mean(-1))  # (n, M, C)
    clip = ((at_rail >= clip_frac) & (sd >= flat_sd)).any(-1) & (nanfrac == 0)
    return erased, erased | flat | clip


def change_steps(lab):
    """Labelled steps whose label differs from the previous labelled step's label (gaps of -1 allowed)."""
    out = np.zeros(len(lab), bool)
    last = -1
    for t, v in enumerate(lab):
        if v < 0:
            continue
        if last >= 0 and v != last:
            out[t] = True
        last = v
    return out


def sample_changes(y):
    """Sample indices where a new labelled activity begins after a different one."""
    seg = np.flatnonzero(np.r_[True, y[1:] != y[:-1]])
    out, last = [], -1
    for s in seg:
        v = y[s]
        if v < 0:
            continue
        if last >= 0 and v != last:
            out.append(int(s))
        last = v
    return np.asarray(out, int)


# ------------------------------------------------------------------------------------------ scoring
def softmax(x, T=1.0):
    z = x / T
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def scaled_lik(logits, temps, nu, erased):
    """Heads' logits (n, M, K) -> scaled likelihoods with sum_k nu_k s = 1; erased steps -> all ones."""
    p = np.stack([softmax(logits[:, m], temps[m]) for m in range(logits.shape[1])], 1)
    s = scaled_likelihood(np.clip(p, 1e-6, 1.0), nu)
    s[erased] = 1.0
    return s


def conformal_loge(score, cal, kappa=KAPPA, decimals=4, seed=0, groups=None, cal_groups=None, min_group=30):
    """Conformal p-value of `score` against clean calibration scores (larger = more suspicious), per
    sensor, turned into a log e-value with the calibrator kappa p^(kappa-1). score (..., M), cal (n, M).
    Scores are rounded to `decimals` and ties broken uniformly at random (smoothed p-value), so float noise
    around a point mass of calibration scores cannot produce tiny p-values.
    Mondrian: with groups (..., M) / cal_groups (n, M) (e.g. the state the OTHER sensors indicate), each
    score is ranked only against calibration scores of its own group (pooled if the group has fewer than
    min_group). X2: without it, a score whose level depends on the active class gets small p-values
    whenever that class is active, and evidence accumulates with no fault."""
    rng = np.random.default_rng(seed)
    sc = np.round(np.asarray(score, float), decimals)
    u = rng.random(sc.shape)
    out = np.empty(sc.shape, float)
    for m in range(cal.shape[1]):
        cm = np.round(cal[:, m], decimals)
        x, um = sc[..., m], u[..., m]
        p = np.empty(x.shape, float)
        keys = [None] if groups is None else np.unique(groups[..., m])
        for k in keys:
            sel = np.ones(x.shape, bool) if k is None else (groups[..., m] == k)
            c = cm if k is None else cm[cal_groups[:, m] == k]
            if len(c) < min_group:
                c = cm
            c = np.sort(c)
            hi = np.searchsorted(c, x[sel], side="right")
            lo = np.searchsorted(c, x[sel], side="left")
            p[sel] = (len(c) - hi + um[sel] * (hi - lo + 1.0)) / (len(c) + 1.0)
        out[..., m] = math.log(kappa) + (kappa - 1.0) * np.log(np.maximum(p, 1e-12))
    return out


def others_state(s, erased):
    """Mondrian group per window and sensor: argmax_k of the product of the OTHER sensors' scaled
    likelihoods (erased sensors left out). s (n, M, K) -> (n, M) int."""
    ls = np.where(erased[..., None], 0.0, np.log(s))
    oth = ls.sum(1, keepdims=True) - ls
    return oth.argmax(-1)


def temper_factor(le):
    """Effective-sample-size factor (1 - rho) / (1 + rho) from the lag-1 autocorrelation rho of clean
    per-step log e-values (T, M). Positively correlated steps are not independent evidence: an AR(1) sum
    has variance inflated by (1 + rho) / (1 - rho), so the per-step log-LR is tempered by its inverse.
    Returns (factor, rho)."""
    rs = [np.corrcoef(le[:-1, m], le[1:, m])[0, 1] for m in range(le.shape[1]) if le[:, m].std() > 0]
    rho = float(np.clip(np.mean(rs), 0.0, 0.95)) if rs else 0.0
    return (1.0 - rho) / (1.0 + rho), rho


def z_raw_loge(s, A, nu):
    """Raw model-based log e-values on a stream, with a negligible burst prior (used for calibration)."""
    return erase_v3(s[None], A, 1e9, prior=nu, alpha=1e-9, beta=0.5)["loge"][0]


# ----------------------------------------------------------------------------------------- decoders
def per_sensor_hmm(s, A, nu):
    return np.stack([hmm.forward(s[:, m], A, nu) for m in range(s.shape[1])], 1)   # (n, M, K)


def vote(beliefs):
    """2-of-3 (L-of-M majority) over per-sensor argmaxes; no majority -> most confident sensor.
    Returns a belief-like array (mean of the sensors that voted with the winner)."""
    n, M, K = beliefs.shape
    am = beliefs.argmax(-1)
    counts = np.stack([(am == k).sum(1) for k in range(K)], 1)
    win = counts.argmax(1)
    nomaj = counts.max(1) < (M // 2 + 1)
    conf = beliefs.max(-1)
    win[nomaj] = am[np.arange(n), conf.argmax(1)][nomaj]
    sel = (am == win[:, None])
    b = (beliefs * sel[..., None]).sum(1) / np.maximum(sel.sum(1, keepdims=True), 1)
    return b


def run_decoders(s, A, nu, flagged, h, z_cal=None, critic_le=None, recon_le=None, which=None, z_temper=1.0,
                 erased=None):
    """All decoders on one window stream. s (n, M, K); flagged (n, M) exogenous flags (erasures included).
    z_cal: (cal raw model-based log e-values (n, M), their Mondrian groups, this stream's groups (n, M)),
           or a plain calibration array (no Mondrian), or None for exact e-values.
    critic_le: (n, M, M) pairwise (preferred) or (n, M) per-step log e-values of the critic;
    recon_le: (n, M) per-step log e-values of the reconstruction detector.
    Returns name -> dict(belief (n, K), pi (n, M) or None, Gamma (n, M) or None)."""
    out = {}
    erased = np.zeros(flagged.shape, bool) if erased is None else erased
    S = np.prod(s, 1)
    out["PoE (static)"] = {"belief": nu * S / (nu * S).sum(-1, keepdims=True)}
    out["HMM fused"] = {"belief": hmm.forward(S, A, nu)}
    pi_any = 1 - np.prod(1 - flagged.astype(float), 1)
    out["Gated HMM fused"] = {"belief": hmm.forward((1 - pi_any[:, None]) * S + pi_any[:, None], A, nu)}
    fl = flagged.astype(float)[..., None]                   # per-sensor gating: same flags, no syndrome
    out["Flags-only HMM (per sensor)"] = {"belief": hmm.forward(np.prod((1 - fl) * s + fl, 1), A, nu)}
    if s.shape[1] >= 3:
        out["Vote L-of-M"] = {"belief": vote(per_sensor_hmm(s, A, nu))}
    zfn = None
    if z_cal is not None:
        zc, zg, g = z_cal if isinstance(z_cal, tuple) else (z_cal, None, None)
        zfn = lambda le, t: (z_temper * conformal_loge(                      # noqa: E731
            le, zc, seed=t, groups=None if g is None else g[t][None], cal_groups=zg)) * (~erased[t])[None]
    pe = flagged.astype(float)[None]
    cfgs = {"ERASE v3 (z)": dict(z_loge_fn=zfn)}
    if critic_le is not None:
        key = "pair_loge" if critic_le.ndim == 3 else "extra_loge"
        cfgs["ERASE v3 (critic)"] = {"use_z": False, key: critic_le[None]}
        if key == "pair_loge":
            cfgs["ERASE v3.1 (critic)"] = {"use_z": False, key: critic_le[None], "explain_away": True}
        cfgs["ERASE v3 (z+critic)"] = {"z_loge_fn": zfn, key: critic_le[None]}
    if recon_le is not None:
        cfgs["Recon-FD (same decoder)"] = dict(use_z=False, extra_loge=recon_le[None])
    for name, kw in cfgs.items():
        if which is not None and name not in which:
            continue
        o = erase_v3(s[None], A, h, prior=nu, alpha=ALPHA, beta=BETA, pi_exo=pe, **kw)
        out[name] = {"belief": o["belief"][0], "pi": o["pi"][0], "Gamma": o["Gamma"][0], "loge": o["loge"][0]}
    return out


# ------------------------------------------------------------------------------------------ metrics
def macro_f1(y, p, K):
    """Macro-F1 over the classes present in y (the test subject's activities); predictions into absent
    classes still count as errors of the true class."""
    f = []
    for k in range(K):
        tp = ((p == k) & (y == k)).sum()
        fp = ((p == k) & (y != k)).sum()
        fn = ((p != k) & (y == k)).sum()
        if tp + fn == 0:
            continue
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f)) if f else float("nan")


def cell_masks(lab, fault_w, win_change=8):
    ok = lab >= 0
    ch = change_steps(lab)
    since = np.full(len(lab), 10 ** 9)
    last, count = -10 ** 9, 10 ** 9
    for t in range(len(lab)):
        if ch[t]:
            count = 0
        if lab[t] >= 0:
            since[t] = count
            count += 1
    changing = since < win_change
    corr = fault_w.any(-1)
    return {"clean-stable": ok & ~corr & ~changing, "corrupted-stable": ok & corr & ~changing,
            "clean-changing": ok & ~corr & changing, "corrupted-changing": ok & corr & changing,
            "all": ok}


def eval_beliefs(lab, belief, fault_w, K, win_change=8):
    pred = belief.argmax(-1)
    res = {}
    for c, m in cell_masks(lab, fault_w, win_change).items():
        res[c + " acc"] = float((pred[m] == lab[m]).mean()) if m.any() else float("nan")
        res[c + " n"] = int(m.sum())
    m = lab >= 0
    res["macroF1"] = macro_f1(lab[m], pred[m], K)
    conf = belief.max(-1)[m]
    err = pred[m] != lab[m]
    # exactly 80% coverage; ties (saturated beliefs) broken at random so no method keeps extra windows
    order = np.lexsort((np.random.default_rng(0).random(len(conf)), -conf))
    keep = order[:int(np.ceil(0.8 * len(conf)))]
    res["risk@80%"] = float(err[keep].mean())
    return res


def eval_alarms(o, fault_w, h, erased=None):
    """Attribution AUROC (pi vs fault label per window-sensor), detection, isolation and delay per fault
    episode (alarm events = Gamma >= h). Delay here: steps from the first window that is >= 50% faulty to
    the first alarm on that sensor, continuous CUSUM (not restarted at onset; the delay-law check in
    x02_raw restarts it and counts from the first fully faulty window)."""
    from sklearn.metrics import roc_auc_score
    pi, G = o["pi"], o["Gamma"]
    keep = np.ones_like(fault_w, bool) if erased is None else ~erased
    res = {}
    y, sc = fault_w[keep], pi[keep]
    res["attr_AUROC"] = float(roc_auc_score(y, sc)) if 0 < y.sum() < len(y) else float("nan")
    alarm = G >= h
    det, iso, delays, n_ep, n_any = 0, 0, [], 0, 0
    for m in range(fault_w.shape[1]):
        on = fault_w[:, m].astype(int)
        st = np.flatnonzero(np.diff(np.r_[0, on]) == 1)
        en = np.flatnonzero(np.diff(np.r_[on, 0]) == -1) + 1
        for a, b in zip(st, en):
            n_ep += 1
            hit = np.flatnonzero(alarm[a:b, m])
            if hit.size:
                det += 1
                delays.append(int(hit[0]))
            anyal = np.flatnonzero(alarm[a:b].any(-1))
            if anyal.size:
                n_any += 1
                t1 = a + anyal[0]
                iso += int(alarm[t1, m] and alarm[t1].sum() == 1)
    res["episodes"] = n_ep
    res["alarmed_episodes"], res["isolated_episodes"] = n_any, iso      # for pooled isolation (sum / sum)
    res["detect"] = det / max(n_ep, 1)
    # isolate: of the episodes with ANY alarm, the first alarm names the faulty sensor alone
    res["isolate"] = iso / n_any if n_any else float("nan")
    # alarms on a channel that is not faulty at that step (wrong-channel / false alarms in faulty streams)
    res["wrong_channel_alarms"] = int((alarm & ~fault_w).sum())
    res["delay_mean"] = float(np.mean(delays)) if delays else float("nan")
    res["delay_median"] = float(np.median(delays)) if delays else float("nan")
    res["alarm_events"] = int(alarm.sum())
    return res


# --------------------------------------------------------------------------------------- injection
def schedule_faults(T, M, fs, families, rng, changes, n_cols, coverage=0.2, burst_s=(10.0, 120.0)):
    groups = [list(range(i, i + 3)) for i in range(0, n_cols - n_cols % 3, 3)]
    return inject.schedule(T, M, fs, families, rng, coverage=coverage, burst_s=burst_s, changes=changes,
                           near_change=0.5, near_s=10.0, one_at_a_time=True, n_cols=n_cols, groups=groups)
