"""Generic fold runner shared by X2 (raw synthetic streams) and X3-X5 (PAMAP2).

fit_fold   : heads (one per sensor), critic, reconstruction MLP and calibration tables, all on CLEAN
             training / validation subjects.
eval_stream: inject a fault schedule into a test stream, window it, score it, run every decoder and
             return per-method metrics plus the raw arrays needed for pooled statistics.
"""
from __future__ import annotations

import math
import time

import numpy as np

from caf import pipe
from caf.decode import hmm
from caf.models import train as tr


def stream_windows(X, y, win, hop):
    W, nanfrac, starts = pipe.make_windows(X, win, hop)
    lab = pipe.window_labels(y, starts, win)
    return W, nanfrac, starts, lab


def fit_fold(streams, train_ids, val_id, K, win, hop, min_gap_s, seed=0, log=print, critic_epochs=20,
             critic_widths=None, label_noise=0.0, critic_shift=0):
    """streams: id -> dict(X (T, M, C) normalised, y (T,)). Returns a fold model dict."""
    t0 = time.time()
    tr_w = {i: stream_windows(streams[i]["X"], streams[i]["y"], win, hop) for i in train_ids}
    va_all = stream_windows(streams[val_id]["X"], streams[val_id]["y"], win, hop)
    half = len(va_all[0]) // 2          # first half: early stopping + temperature; second half: calibration
    va_w = tuple(a[:half] for a in va_all)
    ca_w = tuple(a[half:] for a in va_all)
    M = tr_w[train_ids[0]][0].shape[1]
    hop_s = hop / streams[train_ids[0]]["fs"]
    min_gap = int(math.ceil(min_gap_s / hop_s))
    # class prior and transition matrix from training labels
    labs = np.concatenate([tr_w[i][3] for i in train_ids])
    nu = np.bincount(labs[labs >= 0], minlength=K).astype(float) + 1.0
    nu /= nu.sum()
    seqs = []
    for i in train_ids:
        lab = tr_w[i][3]
        seqs.append(lab[lab >= 0])                                  # labelled steps in order
    A = hmm.transition_from_labels(seqs, K, alpha=1.0)
    # heads
    heads, temps, hinfo = [], [], []
    for m in range(M):
        Xtr = np.concatenate([tr_w[i][0][:, m][(tr_w[i][3] >= 0) & (tr_w[i][1][:, m] <= 0.2)] for i in train_ids])
        ytr = np.concatenate([tr_w[i][3][(tr_w[i][3] >= 0) & (tr_w[i][1][:, m] <= 0.2)] for i in train_ids])
        if label_noise > 0:                                         # X13 S6: flip a share of labels to another class
            nrng = np.random.default_rng(seed + 100 + m)
            flip = nrng.random(len(ytr)) < label_noise
            ytr = ytr.copy()
            ytr[flip] = (ytr[flip] + nrng.integers(1, K, flip.sum())) % K
        okv = (va_w[3] >= 0) & (va_w[1][:, m] <= 0.2)
        model, T, info = tr.train_head(Xtr, ytr, va_w[0][okv, m], va_w[3][okv].astype(int), K, seed=seed + m)
        heads.append(model)
        temps.append(T)
        hinfo.append(info)
        log(f"  head {m}: val acc {info['val_acc']:.3f}, T {T:.2f}, epochs {info['epochs']} ({time.time() - t0:.0f} s)")
    # critic on clean windows with every sensor present
    Wc, sub, pos, av = [], [], [], []
    for k, i in enumerate(train_ids):
        W, nf, st, lab = tr_w[i]
        ok = (nf <= 0.2).all(1)
        Wc.append(W[ok])
        sub.append(np.full(ok.sum(), k))
        pos.append(np.flatnonzero(ok))
        av.append(np.ones((ok.sum(), M), bool))
    Wc, sub, pos, av = map(np.concatenate, (Wc, sub, pos, av))
    okv = (va_w[1] <= 0.2).all(1)
    critic, cinfo = tr.train_critic(Wc, av, sub, pos, min_gap, seed=seed, epochs=critic_epochs, widths=critic_widths,
                                    sensor_shift=critic_shift,
                                    Wva=va_w[0][okv], ava=np.ones((okv.sum(), M), bool),
                                    subj_va=np.zeros(okv.sum(), int), pos_va=np.flatnonzero(okv))
    log(f"  critic: val AUROC aligned vs >= {min_gap_s:.0f} s misaligned {cinfo['val_auroc']} ({time.time() - t0:.0f} s)")
    recon, rnorm = tr.train_recon(tr.window_features(Wc), seed=seed)
    fold = dict(K=K, M=M, win=win, hop=hop, nu=nu, A=A, heads=heads, temps=temps, critic=critic,
                recon=recon, rnorm=rnorm, head_info=hinfo, critic_info=cinfo, min_gap=min_gap)
    # calibration tables on the second (unused) half of the clean validation subject
    okv = (ca_w[1] <= 0.2).all(1)
    sc = score_windows(fold, *ca_w[:2])
    fold["cal_critic"] = -sc["critic_pair"][okv].reshape(okv.sum(), -1)        # (n, M*M), NaN diagonal
    fold["cal_recon"] = sc["recon"][okv]
    fold["cal_groups"] = sc["groups"][okv]
    raw_z = pipe.z_raw_loge(sc["s"], A, nu)
    fold["cal_z"] = raw_z[okv]
    # effective-sample-size tempering per detector, from the clean validation stream itself (in order)
    crit, rec = detector_loge(fold, sc, temper=False)
    zv = pipe.conformal_loge(raw_z, fold["cal_z"], groups=sc["groups"], cal_groups=fold["cal_groups"])
    cflat = np.nan_to_num(crit.reshape(len(crit), -1)[:, [m * crit.shape[1] + j for m in range(crit.shape[1])
                                                         for j in range(crit.shape[1]) if m != j]])
    fold["temper"] = {"z": pipe.temper_factor(zv),
                      "critic": pipe.temper_factor(cflat), "recon": pipe.temper_factor(rec)}
    tf = {k: (round(v[0], 3), round(v[1], 3)) for k, v in fold["temper"].items()}
    log(f"  calibration on subject {val_id}: {okv.sum()} windows; tempering (factor, lag-1 rho) {tf} "
        f"({time.time() - t0:.0f} s)")
    return fold


def score_windows(fold, W, nanfrac):
    erased, flagged = pipe.exo_flags(W, nanfrac)
    M = fold["M"]
    logits = np.stack([tr.predict(fold["heads"][m], _t(W[:, m])) for m in range(M)], 1)
    s = pipe.scaled_lik(logits, fold["temps"], fold["nu"], erased)
    cl = tr.critic_logits(fold["critic"], W, ~erased)
    cp = tr.critic_pair_logits(fold["critic"], W, ~erased)
    rr = tr.recon_residual(fold["recon"], fold["rnorm"], tr.window_features(W))
    return dict(erased=erased, flagged=flagged, logits=logits, s=s, critic_logit=cl, critic_pair=cp, recon=rr,
                groups=pipe.others_state(s, erased))


def _t(x):
    import torch
    return torch.tensor(x, device="cuda" if torch.cuda.is_available() else "cpu")


def detector_loge(fold, sc, temper=True):
    """Per-step log e-values of the learned detectors (conformal against the clean validation subject),
    tempered by each detector's effective-sample-size factor. An erased sensor, or a sensor whose others
    are all erased, gives no evidence."""
    g, cg = sc["groups"], fold["cal_groups"]
    n, M = g.shape
    # pairwise critic: column m*M + j; Mondrian group = the target m's group
    gp, cgp = np.repeat(g, M, 1), np.repeat(cg, M, 1)
    raw = -sc["critic_pair"].reshape(n, -1)
    cal = fold["cal_critic"]
    crit = np.full(raw.shape, np.nan)
    for col in range(M * M):
        if np.isnan(cal[:, col]).all():
            continue
        ok_c = ~np.isnan(cal[:, col])
        ok_t = ~np.isnan(raw[:, col])
        crit[ok_t, col] = pipe.conformal_loge(raw[ok_t, col][:, None], cal[ok_c, col][:, None], seed=1 + col,
                                              groups=gp[ok_t, col][:, None], cal_groups=cgp[ok_c, col][:, None])[:, 0]
    crit = crit.reshape(n, M, M)
    rec = pipe.conformal_loge(sc["recon"], fold["cal_recon"], seed=2, groups=g, cal_groups=cg)
    if temper:
        crit = crit * fold["temper"]["critic"][0]
        rec = rec * fold["temper"]["recon"][0]
    er = sc["erased"]
    blind = er | ((~er).sum(1, keepdims=True) - (~er) < 1)
    crit[blind] = np.nan                                   # no partner -> no pairwise evidence
    rec[blind] = 0.0
    return crit, rec


def eval_stream(fold, X, y, faults, h, mask=None, which=None):
    """Inject `faults` into the clean normalised stream X, then window, score and decode."""
    if faults:
        Xf, mask = pipe.inject.inject(X, faults)
    else:
        Xf, mask = X, np.zeros(X.shape[:2], bool)
    W, nanfrac, starts, lab = stream_windows(Xf, y, fold["win"], fold["hop"])
    fw = pipe.window_mask(mask, starts, fold["win"])
    sc = score_windows(fold, W, nanfrac)
    crit, rec = detector_loge(fold, sc)
    outs = pipe.run_decoders(sc["s"], fold["A"], fold["nu"], sc["flagged"], h,
                             z_cal=(fold["cal_z"], fold["cal_groups"], sc["groups"]),
                             critic_le=crit, recon_le=rec, which=which, z_temper=fold["temper"]["z"][0],
                             erased=sc["erased"])
    res = {}
    for name, o in outs.items():
        r = pipe.eval_beliefs(lab, o["belief"], fw, fold["K"])
        if "pi" in o and fw.any():
            r.update(pipe.eval_alarms(o, fw, h, erased=sc["erased"]))
        elif "pi" in o:
            r["alarm_events"] = int((o["Gamma"] >= h).sum())
        res[name] = r
    return res, dict(lab=lab, fw=fw, outs=outs, sc=sc, crit=crit, rec=rec, starts=starts)


def fold_cached(path, fit_fn):
    """Load a fitted fold (models + calibration) from `path`, or fit it with fit_fn() and save it.
    The cache holds our own trained models (trusted), so it is loaded with weights_only=False."""
    import torch
    from pathlib import Path
    path = Path(path)
    if path.exists():
        return torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=False)
    fold = fit_fn()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fold, path)
    return fold
