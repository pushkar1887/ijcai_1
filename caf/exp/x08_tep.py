"""X8: process fault vs sensor fault on the Tennessee Eastman Process (plan §10, X8; lean design registered
2026-12-07 before any run).

Six unit groups of gauges are the channels; the state is the plant mode (normal + 20 process faults). One
transmitter (an xmeas variable) of one group is broken at a time, offline. Everything is trained on clean
training runs 1-40, calibrated on runs 41-45 (val A), c chosen on runs 46-50 (val B), tested on testing runs.

Run from D:\\ijcai:  .venv\\Scripts\\python -I caf\\exp\\x08_tep.py [--smoke] [--summary]
Models are cached in data/proc/models/x08_*.pt; results in caf/results/x08/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from caf import pipe  # noqa: E402
from caf.data import tep  # noqa: E402
from caf.decode import hmm  # noqa: E402
from caf.decode.erase import erase_v3  # noqa: E402
from caf.models import train as tr  # noqa: E402

PROC = ROOT / "data" / "proc" / "tep"
OUT = ROOT / "caf" / "results" / "x08"
CACHE = ROOT / "data" / "proc" / "models"
WIN, HOP, K = 20, 4, 21                     # 1-h windows, 12-min hop, normal + 20 faults
PER_H = 60.0 / (3 * HOP)                    # decoder steps per hour (5)
H = math.log(1000)
BOUND_H = math.exp(-H) * PER_H              # alarm events per group-hour allowed by the CUSUM bound
GROUPS = list(tep.GROUPS)
GI = [tep.GROUP_INDEX[g] for g in GROUPS]
M = len(GROUPS)
CMAX = max(len(g) for g in GI)
MEAS = [[c for c, v in enumerate(GI[m]) if tep.VARS[v].startswith("xmeas")] for m in range(M)]
HOLDOUT = (1, 12, 14)
HARD = (3, 9, 15)
GRID = (1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08, 0.05)
FAMILIES = ("bias", "drift", "stuck", "precision")
VARIANTS = ("ERASE v3.1 (critic)", "ERASE v3 (critic)", "ERASE v3 (z)", "Recon-FD", "GOS-ARX")
MAIN = "ERASE v3.1 (critic)"
MIN_GAP = 10                                # critic negatives >= 2 h away in the same run
N_SCHED = 2


# ------------------------------------------------------------------------------------------------ data
def load(split):
    d = np.load(PROC / f"{split}.npz")
    return d["X"], d["fault"].astype(int), d["run"].astype(int), int(d["onset"])


def to_groups(X):
    """(N, T, 52) -> (N, T, M, CMAX), zero-padded per group."""
    out = np.zeros(X.shape[:2] + (M, CMAX), np.float32)
    for m, idx in enumerate(GI):
        out[:, :, m, :len(idx)] = X[:, :, idx]
    return out


def windows(G):
    """(N, T, M, C) -> W (N, n, M, C, WIN), starts (n,)."""
    starts = np.arange(0, G.shape[1] - WIN + 1, HOP)
    idx = starts[:, None] + np.arange(WIN)[None]
    return np.ascontiguousarray(G[:, idx].transpose(0, 1, 3, 4, 2)), starts


def labels(fault, starts, onset):
    """Window label: the run's fault if the window starts at/after onset, normal if it ends before, else -1."""
    lab = np.full((len(fault), len(starts)), -1, np.int16)
    for i, f in enumerate(fault):
        if f == 0:
            lab[i] = 0
        else:
            lab[i, starts + WIN <= onset] = 0
            lab[i, starts >= onset] = f
    return lab


def per_var(A):
    """(N, n, M, C) per-group statistic back in the 52-variable order -> (N, n, 52)."""
    out = np.empty(A.shape[:2] + (len(tep.VARS),), np.float32)
    for m, idx in enumerate(GI):
        out[..., idx] = A[..., m, :len(idx)]
    return out


def means52(W):
    """Window means back in the 52-variable order: (N, n, M, C, L) -> (N, n, 52)."""
    return per_var(W.mean(-1))


def feats104(W):
    """Post-hoc PCA features: window mean and window SD of every variable (N, n, 104). Means alone average away
    oscillating faults (14, 19) and noise increases (precision loss)."""
    return np.concatenate([per_var(W.mean(-1)), per_var(W.std(-1))], -1)


GI104 = [idx + [v + len(tep.VARS) for v in idx] for idx in GI]


# ------------------------------------------------------------------------------------------- injection
def draw_fault(rng, T, onset):
    fam = FAMILIES[int(rng.integers(len(FAMILIES)))]
    m = int(rng.integers(M))
    ch = int(rng.choice(MEAS[m]))
    dur = int(rng.integers(80, 241))                         # 4-12 h
    near = bool(rng.random() < 0.5)
    a = int(onset + rng.integers(-20, 21)) if near else int(rng.integers(40, T - dur - 20 + 1))
    a = int(min(max(a, 1), T - dur))
    k = float(rng.uniform(2, 4)) if fam in ("bias", "drift") else float(rng.uniform(1, 2)) if fam == "precision" else 0.0
    return dict(family=fam, group=m, channel=ch, var=tep.VARS[GI[m][ch]], start=a, end=a + dur, k=k,
                sign=float(rng.choice([-1.0, 1.0])), seed=int(rng.integers(2 ** 31)), near_onset=near)


def apply_fault(G, f):
    """G (T, M, C) standardised run (sigma = 1 per variable on fault-free training data). Returns a corrupted
    copy and the sample mask (T, M)."""
    G = G.copy()
    a, b, m, c = f["start"], f["end"], f["group"], f["channel"]
    n = b - a
    if f["family"] == "bias":
        G[a:b, m, c] += f["sign"] * f["k"]
    elif f["family"] == "drift":
        G[a:b, m, c] += f["sign"] * f["k"] * np.linspace(0.0, 1.0, n)
    elif f["family"] == "stuck":
        G[a:b, m, c] = G[a - 1, m, c]
    elif f["family"] == "precision":
        G[a:b, m, c] += np.random.default_rng(f["seed"]).normal(0.0, f["k"], n)
    else:
        raise ValueError(f["family"])
    mask = np.zeros(G.shape[:2], bool)
    mask[a:b, m] = True
    return G, mask


# ------------------------------------------------------------------------------------- classical baselines
def gos_design(X52, m):
    """Group m's window means from the other groups' means now and one step back (innovations-form ARX)."""
    oth = [v for j in range(M) if j != m for v in GI[j]]
    cur = X52[..., oth]
    prev = np.concatenate([cur[:, :1], cur[:, :-1]], 1)
    return np.concatenate([cur, prev], -1), X52[..., GI[m]]


def fit_gos(X52):
    from sklearn.linear_model import Ridge
    out = []
    for m in range(M):
        Xi, Y = gos_design(X52, m)
        Xi, Y = Xi.reshape(-1, Xi.shape[-1]), Y.reshape(-1, Y.shape[-1])
        reg = Ridge(alpha=1.0).fit(Xi, Y)
        R = Y - reg.predict(Xi)
        S = np.cov(R.T) + 1e-6 * np.trace(np.cov(R.T)) / R.shape[1] * np.eye(R.shape[1])
        out.append((reg, np.linalg.inv(S)))
    return out


def gos_score(gos, X52):
    sc = np.empty(X52.shape[:2] + (M,))
    for m, (reg, Si) in enumerate(gos):
        Xi, Y = gos_design(X52, m)
        r = Y - reg.predict(Xi.reshape(-1, Xi.shape[-1])).reshape(Y.shape)
        sc[..., m] = np.einsum("...i,ij,...j->...", r, Si, r)
    return sc


def fit_pca(X52, var=0.9, groups=None):
    X = X52.reshape(-1, X52.shape[-1])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    lam, V = np.linalg.eigh(np.cov(Z.T))
    lam, V = lam[::-1], V[:, ::-1]
    k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), var) + 1)
    P = V[:, :k]
    Ct = np.eye(len(mu)) - P @ P.T
    R = []
    for idx in (GI if groups is None else groups):          # reconstruction-based contribution per group
        Xi = np.eye(len(mu))[:, idx]
        R.append(Ct @ Xi @ np.linalg.pinv(Xi.T @ Ct @ Xi) @ Xi.T @ Ct)
    return dict(mu=mu, sd=sd, P=P, lam=lam[:k], k=k, R=np.stack(R))


def pca_stats(pca, X52):
    Z = (X52 - pca["mu"]) / pca["sd"]
    t = Z @ pca["P"]
    t2 = (t ** 2 / pca["lam"]).sum(-1)
    spe = ((Z - t @ pca["P"].T) ** 2).sum(-1)
    rbc = np.einsum("...i,mij,...j->...m", Z, pca["R"], Z)
    return t2, spe, rbc


# ------------------------------------------------------------------------------------------- the model
def _t(x):
    import torch
    return torch.tensor(x, device="cuda" if torch.cuda.is_available() else "cpu")


def score(model, W):
    """Heads, critic, Recon-FD, GOS and PCA statistics on windows W (N, n, M, C, L); arrays (N, n, ...)."""
    N, n = W.shape[:2]
    F = W.reshape(N * n, M, CMAX, WIN)
    logits = np.stack([tr.predict(model["heads"][m], _t(F[:, m])) for m in range(M)], 1)
    noer = np.zeros((N * n, M), bool)
    s = pipe.scaled_lik(logits, model["temps"], model["nu"], noer)
    cp = tr.critic_pair_logits(model["critic"], F, ~noer)
    rr = tr.recon_residual(model["recon"], model["rnorm"], tr.window_features(F))
    X52 = means52(W)
    t2, spe, rbc = pca_stats(model["pca"], X52)
    out = dict(s=s.reshape(N, n, M, K), critic_pair=cp.reshape(N, n, M, M), recon=rr.reshape(N, n, M),
               gos=gos_score(model["gos"], X52), groups=pipe.others_state(s, noer).reshape(N, n, M),
               t2=t2, spe=spe, rbc=rbc)
    if "pca2" in model:
        out["t2b"], out["speb"], out["rbcb"] = pca_stats(model["pca2"], feats104(W))
    return out


def pca_limits(pca, F):
    t2v, spev, rbcv = pca_stats(pca, F)
    return dict(spe999=float(np.quantile(spev, 0.999)), spe99=float(np.quantile(spev, 0.99)),
                t2_99=float(np.quantile(t2v, 0.99)), rbc999=np.quantile(rbcv.reshape(-1, M), 0.999, axis=0))


def add_pca2(model, Wff, Wvff):
    """Post-hoc stronger PCA baseline on window means + SDs: fit on fault-free training runs, limits from the
    fault-free validation runs (same protocol as the registered PCA)."""
    model["pca2"] = fit_pca(feats104(Wff), groups=GI104)
    model["pca2_lim"] = pca_limits(model["pca2"], feats104(Wvff))


def crit_loge(model, sc, S=None):
    """Tempered Mondrian-conformal pairwise critic log e-values (N, n, |S|, |S|); groups from S only."""
    S = list(range(M)) if S is None else list(S)
    N, n = sc["s"].shape[:2]
    noer = np.zeros((N * n, len(S)), bool)
    g = pipe.others_state(sc["s"].reshape(N * n, M, K)[:, S], noer)
    cg = pipe.others_state(model["cal_s"][:, S], np.zeros((len(model["cal_s"]), len(S)), bool))
    raw = -sc["critic_pair"].reshape(N * n, M, M)
    out = np.full((N * n, len(S), len(S)), np.nan)
    for a, b in itertools.permutations(range(len(S)), 2):
        out[:, a, b] = pipe.conformal_loge(raw[:, S[a], S[b]][:, None], model["cal_critic"][:, S[a], S[b]][:, None],
                                           seed=1 + S[a] * M + S[b], groups=g[:, a][:, None],
                                           cal_groups=cg[:, a][:, None])[:, 0]
    return (out * model["temper"]["critic"]).reshape(N, n, len(S), len(S))


def det_loge(model, sc, temper=True):
    g = sc["groups"].reshape(-1, M)
    out = {}
    for key in ("recon", "gos"):
        le = pipe.conformal_loge(sc[key].reshape(-1, M), model["cal_" + key], seed=2 if key == "recon" else 3,
                                 groups=g, cal_groups=model["cal_groups"])
        out[key] = (le * (model["temper"][key] if temper else 1.0)).reshape(sc[key].shape)
    return out


def decode(model, sc, det, variant, c, S=None):
    s = sc["s"] if S is None else sc["s"][:, :, list(S)]
    kw = {}
    if variant == "ERASE v3 (z)":
        g, tz = sc["groups"], model["temper"]["z"]
        kw["z_loge_fn"] = lambda le, t: c * tz * pipe.conformal_loge(          # noqa: E731
            le, model["cal_z"], seed=t, groups=g[:, t], cal_groups=model["cal_groups"])
    elif "critic" in variant:
        kw.update(use_z=False, pair_loge=c * det["critic"], explain_away=variant.startswith("ERASE v3.1"))
    elif variant == "Recon-FD":
        kw.update(use_z=False, extra_loge=c * det["recon"])
    elif variant == "GOS-ARX":
        kw.update(use_z=False, extra_loge=c * det["gos"])
    else:
        raise ValueError(variant)
    return erase_v3(s, model["A"], H, prior=model["nu"], alpha=pipe.ALPHA, beta=pipe.BETA, **kw)


def hmm_fused(model, sc):
    return hmm.forward(np.prod(sc["s"], 2), model["A"], model["nu"])


STATE_METHODS = ("HMM fused", MAIN, "ERASE v3 (z)", "PCA T2|SPE")
PCA2_STATE, PCA2 = "PCA T2|SPE (mean+SD)", "PCA SPE+RBC (mean+SD)"     # post-hoc stronger baselines


def state_scores(model, sc, beliefs):
    """Process-fault detection score per step: 1 - P(normal) for the decoders; PCA: max of T2 and SPE over their
    99% limits. (Amendment after the smoke test: 'argmax != normal' fires on ~70% of fault-free steps, because
    faults 3, 9, 15 are indistinguishable from normal and share the belief, so FDR is compared at matched FAR.)"""
    lim = model["pca_lim"]
    out = {n: 1.0 - beliefs[n][..., 0] for n in STATE_METHODS if n in beliefs}
    out["PCA T2|SPE"] = np.maximum(sc["t2"] / lim["t2_99"], sc["spe"] / lim["spe99"])
    if "t2b" in sc:
        l2 = model["pca2_lim"]
        out[PCA2_STATE] = np.maximum(sc["t2b"] / l2["t2_99"], sc["speb"] / l2["spe99"])
    return out


def state_thresholds(model, Wv):
    """Each method's detection threshold = 99% quantile of its score on the fault-free VALIDATION runs (41-50),
    i.e. FAR 1% there by construction."""
    sc = score(model, Wv)
    det = det_loge(model, sc)
    det["critic"] = crit_loge(model, sc)
    beliefs = {"HMM fused": hmm_fused(model, sc)}
    for v in (MAIN, "ERASE v3 (z)"):
        beliefs[v] = decode(model, sc, det, v, model["c"][v])["belief"]
    return {n: float(np.quantile(s, 0.99)) for n, s in state_scores(model, sc, beliefs).items()}


def raw_z(model, s):
    return erase_v3(s, model["A"], 1e9, prior=model["nu"], alpha=1e-9, beta=0.5)["loge"]


def fit(train, exclude, smoke, log):
    """train: dict of the training split (W, lab, fault, run). Returns the fitted, calibrated model."""
    t0 = time.time()
    keep = ~np.isin(train["fault"], exclude)
    tr_m = keep & (train["run"] <= 40)
    va_m = keep & (train["run"] >= 41) & (train["run"] <= 45)
    vb_m = keep & (train["run"] >= 46)
    W, lab = train["W"], train["lab"]
    n = W.shape[1]
    Wt, lt = W[tr_m].reshape(-1, M, CMAX, WIN), lab[tr_m].reshape(-1)
    Wa, la = W[va_m].reshape(-1, M, CMAX, WIN), lab[va_m].reshape(-1)
    ok, oka = lt >= 0, la >= 0
    nu = np.bincount(lt[ok], minlength=K).astype(float) + 1.0
    nu /= nu.sum()
    A = hmm.transition_from_labels([lab[i] for i in np.flatnonzero(tr_m)], K, alpha=1.0)
    heads, temps, hinfo = [], [], []
    for m in range(M):
        mod, T, info = tr.train_head(Wt[ok, m], lt[ok].astype(int), Wa[oka, m], la[oka].astype(int), K, seed=m,
                                     epochs=4 if smoke else 30)
        heads.append(mod)
        temps.append(T)
        hinfo.append(info)
        log(f"  head {GROUPS[m]}: val acc {info['val_acc']:.3f}, T {T:.2f}, epochs {info['epochs']} ({time.time() - t0:.0f} s)")
    subj = np.repeat(np.arange(tr_m.sum()), n)
    pos = np.tile(np.arange(n), tr_m.sum())
    critic, cinfo = tr.train_critic(Wt, np.ones((len(Wt), M), bool), subj, pos, MIN_GAP, seed=0,
                                    epochs=2 if smoke else 20, Wva=Wa, ava=np.ones((len(Wa), M), bool),
                                    subj_va=np.repeat(np.arange(va_m.sum()), n), pos_va=np.tile(np.arange(n), va_m.sum()))
    log(f"  critic val AUROC aligned vs >= 2 h misaligned {cinfo['val_auroc']} ({time.time() - t0:.0f} s)")
    recon, rnorm = tr.train_recon(tr.window_features(Wt), seed=0, epochs=10 if smoke else 40)
    ff = (train["fault"] == 0) & (train["run"] <= 40)
    vff = (train["fault"] == 0) & (train["run"] >= 41)
    model = dict(heads=heads, temps=temps, nu=nu, A=A, critic=critic, recon=recon, rnorm=rnorm,
                 gos=fit_gos(means52(W[ff])), pca=fit_pca(means52(W[ff])), exclude=list(exclude),
                 head_info=hinfo, critic_info=cinfo)
    # PCA limits from the fault-free validation runs (out of sample)
    t2v, spev, rbcv = pca_stats(model["pca"], means52(W[vff]))
    model["pca_lim"] = dict(spe999=float(np.quantile(spev, 0.999)), spe99=float(np.quantile(spev, 0.99)),
                            t2_99=float(np.quantile(t2v, 0.99)),
                            rbc999=np.quantile(rbcv.reshape(-1, M), 0.999, axis=0))
    add_pca2(model, W[ff], W[vff])
    # conformal tables on val A (clean sensors, every known plant state)
    model["temper"] = {"critic": 1.0, "recon": 1.0, "gos": 1.0, "z": 1.0}
    sa = score(model, W[va_m])
    nA = va_m.sum() * n
    model["cal_s"] = sa["s"].reshape(nA, M, K)
    model["cal_groups"] = sa["groups"].reshape(nA, M)
    model["cal_critic"] = -sa["critic_pair"].reshape(nA, M, M)
    model["cal_recon"] = sa["recon"].reshape(nA, M)
    model["cal_gos"] = sa["gos"].reshape(nA, M)
    zr = raw_z(model, sa["s"])
    model["cal_z"] = zr.reshape(nA, M)
    # effective-sample-size tempering from val A itself (runs concatenated in order)
    crit = crit_loge(model, sa).reshape(nA, M * M)
    crit = crit[:, [a * M + b for a in range(M) for b in range(M) if a != b]]
    dl = det_loge(model, sa, temper=False)
    zv = pipe.conformal_loge(model["cal_z"], model["cal_z"], groups=model["cal_groups"], cal_groups=model["cal_groups"])
    model["temper"] = {"critic": pipe.temper_factor(crit)[0], "recon": pipe.temper_factor(dl["recon"].reshape(nA, M))[0],
                       "gos": pipe.temper_factor(dl["gos"].reshape(nA, M))[0], "z": pipe.temper_factor(zv)[0]}
    log(f"  tempering factors {({k: round(v, 3) for k, v in model['temper'].items()})}; PCA k = {model['pca']['k']}")
    # c* on val B: largest c whose pooled clean alarm rate is <= e^-h per group-step
    sb = score(model, W[vb_m])
    detb = det_loge(model, sb)
    detb["critic"] = crit_loge(model, sb)
    model["c"] = {}
    for v in VARIANTS:
        for c in GRID:
            rate = float((decode(model, sb, detb, v, c)["Gamma"] >= H).mean())
            if rate <= math.exp(-H):
                break
        model["c"][v] = c
        log(f"  c* {v}: {c} (val B alarm rate {rate:.5f} per group-step; bound {math.exp(-H):.5f})")
    log(f"  model fitted ({time.time() - t0:.0f} s)")
    return model


def cached_fit(tag, *args):
    import torch
    path = CACHE / f"x08_{tag}.pt"
    if path.exists():
        return torch.load(path, map_location="cuda" if torch.cuda.is_available() else "cpu", weights_only=False)
    model = fit(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return model


# ------------------------------------------------------------------------------------------------ metrics
def episode(alarm, fw):
    """One episode per stream. alarm, fw (n, M) bool. Returns detected, delay (h), alarmed, isolated."""
    m = int(fw.any(0).argmax())
    on = fw[:, m]
    a = int(on.argmax())
    b = a + int(np.argmin(on[a:])) if not on[a:].all() else len(on)
    hit = np.flatnonzero(alarm[a:b, m])
    anyal = np.flatnonzero(alarm[a:b].any(-1))
    iso = None
    if anyal.size:
        t1 = a + anyal[0]
        iso = bool(alarm[t1, m] and alarm[t1].sum() == 1)
    return dict(detected=bool(hit.size), delay_h=float(hit[0] / PER_H) if hit.size else None,
                alarmed=bool(anyal.size), isolated=iso)


def pca_alarm(model, sc, b=""):
    lim = model["pca2_lim" if b else "pca_lim"]
    blame = (sc["rbc" + b] / lim["rbc999"]).argmax(-1)
    return (sc["spe" + b] > lim["spe999"])[..., None] & (blame[..., None] == np.arange(M))


def pool(eps):
    eps = [e for e in eps if e is not None]
    al = [e for e in eps if e["alarmed"]]
    d = [e["delay_h"] for e in eps if e["detected"]]
    return dict(n=len(eps), detect=float(np.mean([e["detected"] for e in eps])) if eps else float("nan"),
                isolate=float(np.mean([e["isolated"] for e in al])) if al else float("nan"), n_alarmed=len(al),
                n_isolated=int(sum(e["isolated"] for e in al)), delay_h=float(np.median(d)) if d else float("nan"))


def evaluate(model, test, smoke, log):
    """Clean + N_SCHED faulted copies of every test run. Returns a JSON-able result dict."""
    t0 = time.time()
    G, fault, run, onset = test["G"], test["fault"], test["run"], test["onset"]
    N, T = G.shape[:2]
    Wc, starts = windows(G)
    lab = labels(fault, starts, onset)
    res = {"runs": [dict(fault=int(f), run=int(r)) for f, r in zip(fault, run)], "c": model["c"],
           "temper": model["temper"], "head_val_acc": [h["val_acc"] for h in model["head_info"]],
           "critic_val_auroc": model["critic_info"].get("val_auroc"), "pca_k": model["pca"]["k"]}
    # ---- clean copies: state metrics and false sensor alarms
    sc = score(model, Wc)
    det = det_loge(model, sc)
    det["critic"] = crit_loge(model, sc)
    beliefs = {"HMM fused": hmm_fused(model, sc)}
    alarms = {}
    for v in VARIANTS:
        o = decode(model, sc, det, v, model["c"][v])
        beliefs[v] = o["belief"]
        alarms[v] = o["Gamma"] >= H
    alarms["PCA SPE+RBC"] = pca_alarm(model, sc)
    if "pca2" in model:
        alarms[PCA2] = pca_alarm(model, sc, "b")
    hours = Wc.shape[1] / PER_H
    res["false_alarms"] = {v: {int(f): float(a[fault == f].sum() / ((fault == f).sum() * hours * M))
                               for f in np.unique(fault)} for v, a in alarms.items()}
    post = starts >= onset
    okl = lab >= 0
    res["state"] = {name: dict(acc_clean=float((b.argmax(-1)[okl] == lab[okl]).mean())) for name, b in beliefs.items()}
    res["state_thr"] = model["state_thr"]
    for name, s_ in state_scores(model, sc, beliefs).items():
        dt = s_ > model["state_thr"][name]
        res["state"].setdefault(name, {}).update(
            far=float(dt[fault == 0].mean()),
            fdr={int(f): float(dt[fault == f][:, post].mean()) for f in range(1, 21) if (fault == f).any()})
    log(f"  clean copies scored and decoded ({time.time() - t0:.0f} s)")
    # ---- faulted copies
    eps = {v: [] for v in list(VARIANTS) + ["PCA SPE+RBC"] + ([PCA2] if "pca2" in model else [])}
    corr_acc = {"HMM fused": [], MAIN: []}
    faults_log, ladder_store = [], []
    for k in range(N_SCHED):
        Gf, masks, fl = np.empty_like(G), np.empty((N, T, M), bool), []
        for i in range(N):
            f = draw_fault(np.random.default_rng([8000, int(fault[i]), int(run[i]), k]), T, onset)
            Gf[i], masks[i] = apply_fault(G[i], f)
            fl.append(dict(f, fault=int(fault[i]), run=int(run[i]), sched=k))
        Wf, _ = windows(Gf)
        del Gf
        fw = np.stack([pipe.window_mask(masks[i], starts, WIN) for i in range(N)])
        sf = score(model, Wf)
        del Wf
        detf = det_loge(model, sf)
        detf["critic"] = crit_loge(model, sf)
        al = {v: None for v in eps}
        for v in VARIANTS:
            o = decode(model, sf, detf, v, model["c"][v])
            al[v] = o["Gamma"] >= H
            if v == MAIN:
                bm = o["belief"].argmax(-1)
        al["PCA SPE+RBC"] = pca_alarm(model, sf)
        if "pca2" in model:
            al[PCA2] = pca_alarm(model, sf, "b")
        bh = hmm_fused(model, sf).argmax(-1)
        for i in range(N):
            for v in eps:
                e = episode(al[v][i], fw[i])
                e.update(family=fl[i]["family"], fault=fl[i]["fault"], near_onset=fl[i]["near_onset"],
                         group=fl[i]["group"], k=fl[i]["k"], run=fl[i]["run"])
                eps[v].append(e)
            cw = fw[i].any(-1) & (lab[i] >= 0)
            corr_acc["HMM fused"].append(float((bh[i][cw] == lab[i][cw]).mean()) if cw.any() else None)
            corr_acc[MAIN].append(float((bm[i][cw] == lab[i][cw]).mean()) if cw.any() else None)
        faults_log += fl
        ladder_store.append((sf, fw, [f["group"] for f in fl]))
        log(f"  faulted copies, schedule {k} ({time.time() - t0:.0f} s)")
    res["episodes"] = eps
    res["corr_acc"] = corr_acc
    res["faults"] = faults_log
    # ---- ladder: ERASE v3.1 (critic) on every subset S of size 2..6 that contains the faulty group
    lad = {}
    for Ms in range(2, M + 1):
        rec, clean_ev, clean_gh = [], 0, 0.0
        for S in itertools.combinations(range(M), Ms):
            for sf, fw, grp in ladder_store:
                sel = np.array([g in S for g in grp])
                if not sel.any():
                    continue
                sub = {key: sf[key][sel] for key in ("s", "critic_pair", "groups")}
                d = {"critic": crit_loge(model, sub, S)}
                a = decode(model, sub, d, MAIN, model["c"][MAIN], S=S)["Gamma"] >= H
                for j, i in enumerate(np.flatnonzero(sel)):
                    rec.append(episode(a[j], fw[i][:, list(S)]))
            c0 = fault == 0
            sub = {key: sc[key][c0] for key in ("s", "critic_pair", "groups")}
            a = decode(model, sub, {"critic": crit_loge(model, sub, S)}, MAIN, model["c"][MAIN], S=S)["Gamma"] >= H
            clean_ev += int(a.sum())
            clean_gh += c0.sum() * hours * Ms
        lad[Ms] = dict(pool(rec), clean_alarms_per_group_h=clean_ev / clean_gh)
        log(f"  ladder M = {Ms}: {lad[Ms]} ({time.time() - t0:.0f} s)")
    res["ladder"] = lad
    return res


def eval_unseen(model, test, log):
    """False sensor alarms per group-hour on clean copies (for the leave-3-out comparison)."""
    G, fault = test["G"], test["fault"]
    Wc, _ = windows(G)
    sc = score(model, Wc)
    det = det_loge(model, sc)
    det["critic"] = crit_loge(model, sc)
    hours = Wc.shape[1] / PER_H
    out = {}
    for v in VARIANTS:
        a = decode(model, sc, det, v, model["c"][v])["Gamma"] >= H
        out[v] = {int(f): float(a[fault == f].sum() / ((fault == f).sum() * hours * M)) for f in np.unique(fault)}
    log(f"  leave-3-out model on clean copies: {({v: out[v] for v in (MAIN,)})}")
    return out


# ------------------------------------------------------------------------------------------------ summary
def boot_iso(eps_a, eps_b, runs, B=2000, seed=0):
    """Run bootstrap of pooled isolation difference a - b (isolation = isolated / alarmed episodes)."""
    rng = np.random.default_rng(seed)
    ur = sorted(set(runs))
    idx = {r: [i for i, x in enumerate(runs) if x == r] for r in ur}

    def iso(eps, sel):
        al = [eps[i]["isolated"] for i in sel if eps[i]["alarmed"]]
        return np.mean(al) if al else np.nan
    allsel = [i for r in ur for i in idx[r]]
    point = iso(eps_a, allsel) - iso(eps_b, allsel)
    bs = []
    for _ in range(B):
        pick = rng.choice(len(ur), len(ur))
        sel = [i for p in pick for i in idx[ur[p]]]
        bs.append(iso(eps_a, sel) - iso(eps_b, sel))
    return float(point), float(np.nanquantile(bs, 0.025)), float(np.nanquantile(bs, 0.975))


def boot_rate(eps_a, eps_b, runs, B=2000, seed=0):
    """Post-hoc: run bootstrap of the difference in correct isolations per EPISODE (alarmed and isolated / all)."""
    rng = np.random.default_rng(seed)
    ur = sorted(set(runs))
    idx = [[i for i, x in enumerate(runs) if x == r] for r in ur]
    ya = np.array([[bool(eps_a[i]["isolated"]) for i in ix] for ix in idx], float).mean(1)
    yb = np.array([[bool(eps_b[i]["isolated"]) for i in ix] for ix in idx], float).mean(1)
    d = ya - yb
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))


def summarize(res, unseen):
    L = []
    nf = sum(1 for r in res["runs"] if r["fault"] == 0)
    L.append(f"X8 TEP (Rieth et al.), {len(res['runs'])} test runs ({nf} fault-free, {len(res['runs']) - nf} with a process "
             f"fault from 8 h), {N_SCHED} faulted copies each; windows 1 h, hop 12 min; h = log 1000; alpha = {pipe.ALPHA}, "
             f"beta = {pipe.BETA}. Bound: {BOUND_H:.4f} alarm events per group-hour. 1 seed.")
    L.append(f"head val acc ({', '.join(GROUPS)}): {[round(x, 3) for x in res['head_val_acc']]}")
    L.append(f"critic val AUROC aligned vs >= 2 h misaligned: {res['critic_val_auroc']}")
    L.append(f"c* (val B): {res['c']}; tempering: {({k: round(v, 3) for k, v in res['temper'].items()})}; PCA k = {res['pca_k']}")
    L.append("")
    # X8-1
    st = res["state"]
    det_f = [f for f in range(1, 21) if f not in HARD and f in {int(x) for x in st["HMM fused"]["fdr"]}]
    L.append("X8-1 process-fault detection on clean copies at matched FAR (threshold: 1% FAR on fault-free validation runs): "
             "FDR = share of post-onset steps flagged; FAR on fault-free test runs")
    L.append(f"{'method':<22}{'FAR':>7}{'FDR 17 det.':>13}{'FDR 3/9/15':>12}  per fault 1..20")
    for name in [n for n in list(STATE_METHODS) + [PCA2_STATE] if n in st]:
        fdr = {int(k): v for k, v in st[name]["fdr"].items()}
        L.append(f"{name:<22}{st[name]['far']:>7.3f}{np.mean([fdr[f] for f in det_f]):>13.3f}"
                 f"{np.mean([fdr[f] for f in HARD if f in fdr]):>12.3f}  " + " ".join(f"{fdr[f]:.2f}" for f in sorted(fdr)))
    L.append(f"state accuracy on clean copies: HMM fused {st['HMM fused']['acc_clean']:.3f}, {MAIN} {st[MAIN]['acc_clean']:.3f}")
    L.append("")
    # sensor faults
    eps = res["episodes"]
    ctx = {"fault-free run": lambda e: e["fault"] == 0,
           "process run, near onset": lambda e: e["fault"] > 0 and e["near_onset"],
           "process run, other": lambda e: e["fault"] > 0 and not e["near_onset"],
           "process runs (all)": lambda e: e["fault"] > 0, "all": lambda e: True}
    L.append("Sensor-fault episodes (one transmitter): detect / isolate (of alarmed) / median delay h [n alarmed of n]")
    for cname, cf in ctx.items():
        L.append(f"  {cname}")
        for v, ev in eps.items():
            p = pool([e for e in ev if cf(e)])
            L.append(f"    {v:<22} {p['detect']:.3f} / {p['isolate']:.3f} / {p['delay_h']:.1f} h  [{p['n_alarmed']} of {p['n']}]")
    L.append("  by family (all contexts)")
    for v, ev in eps.items():
        L.append(f"    {v:<22} " + "  ".join(
            f"{fam} {pool([e for e in ev if e['family'] == fam])['detect']:.2f}/{pool([e for e in ev if e['family'] == fam])['isolate']:.2f}"
            for fam in FAMILIES))
    L.append("  by group of the broken gauge, ERASE v3.1 (critic) detect/isolate: " + "  ".join(
        f"{GROUPS[m]} {pool([e for e in eps[MAIN] if e['group'] == m])['detect']:.2f}/{pool([e for e in eps[MAIN] if e['group'] == m])['isolate']:.2f}"
        for m in range(M)))
    L.append("")
    # X8-2..X8-4
    bs = [e for e in eps[MAIN] if e["family"] in ("bias", "stuck")]
    x82 = pool(bs)["isolate"]
    L.append(f"X8-2 ERASE v3.1 isolation on bias + stuck (M = 6): {x82:.3f} (detect {pool(bs)['detect']:.3f}, n = {len(bs)})")
    pr = [i for i, e in enumerate(eps[MAIN]) if e["fault"] > 0]
    d, lo, hi = boot_iso([eps[MAIN][i] for i in pr], [eps["PCA SPE+RBC"][i] for i in pr], [eps[MAIN][i]["run"] * 100 + eps[MAIN][i]["fault"] for i in pr])
    L.append(f"X8-3 process-fault runs: isolation ERASE v3.1 - PCA SPE+RBC = {d:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}] (run bootstrap)")
    L.append("  post-hoc (not registered): correct isolations per EPISODE (alarmed and isolated / all), process-fault runs:")
    for v in eps:
        L.append(f"    {v:<22} {np.mean([bool(eps[v][i]['isolated']) for i in pr]):.3f}")
    rk = [eps[MAIN][i]["run"] * 100 + eps[MAIN][i]["fault"] for i in pr]
    for ref in [r for r in ("PCA SPE+RBC", PCA2) if r in eps]:
        for a_ in (MAIN, "ERASE v3 (z)"):
            d2, lo2, hi2 = boot_rate([eps[a_][i] for i in pr], [eps[ref][i] for i in pr], rk)
            L.append(f"    {a_} - {ref} = {d2:+.3f}  95% CI [{lo2:+.3f}, {hi2:+.3f}] (run bootstrap)")
    if PCA2 in eps:
        d3, lo3, hi3 = boot_iso([eps[MAIN][i] for i in pr], [eps[PCA2][i] for i in pr], rk)
        L.append(f"  post-hoc: isolation (of alarmed) ERASE v3.1 - {PCA2} = {d3:+.3f}  95% CI [{lo3:+.3f}, {hi3:+.3f}]")
    gb0 = pool([e for e in eps["GOS-ARX"] if e["family"] == "bias" and e["fault"] == 0])
    gb1 = pool([e for e in eps["GOS-ARX"] if e["family"] == "bias" and e["fault"] > 0])
    L.append(f"X8-4 GOS-ARX on bias: fault-free runs detect/isolate {gb0['detect']:.3f}/{gb0['isolate']:.3f} (n {gb0['n']}); "
             f"process runs {gb1['detect']:.3f}/{gb1['isolate']:.3f} (n {gb1['n']})")
    L.append("")
    # X8-5 validity
    fa = res["false_alarms"]
    L.append(f"X8-5 false sensor alarms on clean copies, events per group-hour (bound {BOUND_H:.4f}; 2x = {2 * BOUND_H:.4f})")
    L.append(f"    {'method':<22}{'fault-free':>12}{'known proc.':>13}{'max fault':>11}")
    for v, d_ in fa.items():
        d_ = {int(k): x for k, x in d_.items()}
        proc = [d_[f] for f in d_ if f > 0]
        worst = max((f for f in d_ if f > 0), key=lambda f: d_[f])
        L.append(f"    {v:<22}{d_[0]:>12.4f}{np.mean(proc):>13.4f}{d_[worst]:>8.4f} (f{worst})")
    L.append("")
    # X8-6
    if unseen is not None:
        L.append(f"X8-6 unseen process faults {HOLDOUT}: false sensor alarms per group-hour, main model (saw them) vs leave-3-out model")
        for v in VARIANTS:
            mm = np.mean([fa[v][f] for f in HOLDOUT])
            uu = np.mean([unseen[v][f] for f in HOLDOUT])
            L.append(f"    {v:<22} main {mm:.4f}   leave-3-out {uu:.4f}   (leave-3-out on fault-free {unseen[v][0]:.4f})")
        L.append("")
    # X8-7
    L.append("X8-7 ladder, ERASE v3.1 (critic), every subset containing the faulty group; c* from M = 6")
    for Ms, d_ in sorted(res["ladder"].items(), key=lambda x: int(x[0])):
        L.append(f"    M = {Ms}: detect {d_['detect']:.3f}  isolate {d_['isolate']:.3f}  [{d_['n_alarmed']} alarmed of {d_['n']}]  "
                 f"clean fault-free alarms {d_['clean_alarms_per_group_h']:.4f} per group-hour")
    L.append("")
    # X8-G
    ca = res["corr_acc"]
    pairs = [(a, b) for a, b in zip(ca[MAIN], ca["HMM fused"]) if a is not None and b is not None]
    runs_ = [r["run"] * 100 + r["fault"] for r in res["faults"]]
    runs_ = [r for r, a, b in zip(runs_, ca[MAIN], ca["HMM fused"]) if a is not None and b is not None]
    diff = np.array([a - b for a, b in pairs])
    ur = sorted(set(runs_))
    per = np.array([diff[[i for i, r in enumerate(runs_) if r == u]].mean() for u in ur])
    rng = np.random.default_rng(0)
    bsd = per[rng.integers(0, len(per), (5000, len(per)))].mean(1)
    L.append(f"X8-G corrupted-window state accuracy: {MAIN} {np.mean([a for a, _ in pairs]):.3f} vs HMM fused "
             f"{np.mean([b for _, b in pairs]):.3f}; diff {per.mean():+.3f} 95% CI [{np.quantile(bsd, 0.025):+.3f}, {np.quantile(bsd, 0.975):+.3f}] (run bootstrap, {len(ur)} runs)")
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    out = OUT / ("smoke" if args.smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "x08_log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    if not args.summary:
        t0 = time.time()
        X, fault, run, onset = load("train")
        ff = (fault == 0) & (run <= 40)
        mu = X[ff].reshape(-1, X.shape[-1]).mean(0)
        sd = X[ff].reshape(-1, X.shape[-1]).std(0) + 1e-6
        G = to_groups((X - mu) / sd)
        del X
        W, starts = windows(G)
        del G
        train = dict(W=W, lab=labels(fault, starts, onset), fault=fault, run=run)
        tag = "_smoke" if args.smoke else ""
        log(f"X8 start ({'smoke' if args.smoke else 'full'}); train windows {W.shape}")
        model = cached_fit("main" + tag, train, (), args.smoke, log)
        vff = (train["fault"] == 0) & (train["run"] >= 41)
        if "pca2" not in model:                                   # models cached before the post-hoc baseline
            add_pca2(model, train["W"][(train["fault"] == 0) & (train["run"] <= 40)], train["W"][vff])
        log(f"  post-hoc PCA (mean+SD): k = {model['pca2']['k']}")
        model["state_thr"] = state_thresholds(model, train["W"][vff])
        log(f"  state-detection thresholds (1% FAR on fault-free val runs): {model['state_thr']}")
        l3o = cached_fit("l3o" + tag, train, HOLDOUT, args.smoke, log)
        del train, W
        X, fault, run, onset = load("test")
        per_fault = 2 if args.smoke else 10
        sel = ((fault == 0) & (run <= (4 if args.smoke else 50))) | ((fault > 0) & (run <= per_fault))
        test = dict(G=to_groups((X[sel] - mu) / sd), fault=fault[sel], run=run[sel], onset=onset)
        del X
        log(f"test runs {sel.sum()} ({time.time() - t0:.0f} s)")
        res = evaluate(model, test, args.smoke, log)
        um = np.isin(test["fault"], (0,) + HOLDOUT)
        unseen = eval_unseen(l3o, dict(G=test["G"][um], fault=test["fault"][um]), log)
        res["unseen"] = unseen
        (out / "results.json").write_text(json.dumps(res, default=float), encoding="utf-8")
        log(f"done ({time.time() - t0:.0f} s)")
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    unseen = {v: {int(k): x for k, x in d.items()} for v, d in res["unseen"].items()}
    res["false_alarms"] = {v: {int(k): x for k, x in d.items()} for v, d in res["false_alarms"].items()}
    txt = summarize(res, unseen)
    (out / "summary.txt").write_text(txt, encoding="utf-8")
    log(txt)


if __name__ == "__main__":
    main()
