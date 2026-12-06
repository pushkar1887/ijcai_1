"""
Synthetic sanity check for the IJCAI-27 reboot: corruption vs. change.

Question: when one sensor channel is corrupted (and the corruption can look
exactly like a genuine state change), can a filter that reasons per channel
(CAF) beat filters that gate a single fused stream (EMA, BRD, quality-gated HMM)?

Theory predicts:
  * M = 1 channel  -> no method can separate a mimicking corruption from a real
                      change using the observation; only the quality signal helps.
  * M >= 2, independent corruption -> cross-channel agreement identifies change.
  * common-mode corruption (all channels at once) -> back to the M = 1 regime.

Everything is causal (forward filtering only). numpy only; runs in seconds.
Usage:  python synth.py            (all scenarios, 3 seeds)
"""
import argparse
import json
import os

import numpy as np

EPS = 1e-12


# --------------------------------------------------------------------------- data
def generate(n, T, K, amps, sigma, rho, p_burst, burst_lens, kappa,
             couple, common_mode, rng):
    """Latent Markov class z, M channels of noisy class-probability outputs,
    bursty per-channel corruption that mimics a wrong class (70%) or is pure noise.

    Returns dict with z (n,T), p (n,T,M,K) per-channel head posteriors,
    c (n,T,M) corruption indicators, q (n,T,M) exogenous quality readings.
    """
    M = len(amps)
    z = np.zeros((n, T), dtype=int)
    z[:, 0] = rng.integers(K, size=n)
    for t in range(1, T):
        sw = rng.random(n) < rho
        new = (z[:, t - 1] + rng.integers(1, K, size=n)) % K
        z[:, t] = np.where(sw, new, z[:, t - 1])
    change = np.zeros((n, T), bool)
    change[:, 1:] = z[:, 1:] != z[:, :-1]

    c = np.zeros((n, T, M), bool)
    mimic = np.full((n, T, M), -1)          # -1 = pure-noise corruption
    left = np.zeros((n, M), int)            # remaining burst length
    cls = np.full((n, M), -1)
    for t in range(T):
        start = (rng.random((n, M)) < p_burst) & (left == 0)
        if common_mode:                     # one start event hits every channel
            start = np.repeat(start[:, :1], M, axis=1) & (left == 0)
        if couple > 0:                      # corruption co-occurring with real change
            hit = change[:, t] & (rng.random(n) < couple)
            if common_mode:
                start |= hit[:, None] & (left == 0)
            else:
                ch = rng.integers(M, size=n)
                start[np.arange(n), ch] |= hit & (left[np.arange(n), ch] == 0)
        L = rng.choice(burst_lens, size=(n, M))
        b = (z[:, t][:, None] + rng.integers(1, K, size=(n, M))) % K
        is_mimic = rng.random((n, M)) < 0.7
        if common_mode:                     # same mimic class on every channel
            b = np.repeat(b[:, :1], M, axis=1)
            is_mimic = np.repeat(is_mimic[:, :1], M, axis=1)
        left = np.where(start, L, left)
        cls = np.where(start, np.where(is_mimic, b, -1), cls)
        active = left > 0
        c[:, t] = active
        mimic[:, t] = np.where(active, cls, -1)
        left = np.maximum(left - 1, 0)

    amps = np.asarray(amps, float)
    onehot_z = np.eye(K)[z]                                   # n,T,K
    logits = amps[None, None, :, None] * onehot_z[:, :, None, :] \
        + sigma * rng.standard_normal((n, T, M, K))
    # corrupted channels: mimic a wrong class with the same confidence, or noise
    mim_oh = np.eye(K)[np.clip(mimic, 0, K - 1)]
    corr_logits = np.where((mimic >= 0)[..., None],
                           amps[None, None, :, None] * mim_oh
                           + sigma * rng.standard_normal((n, T, M, K)),
                           2.0 * sigma * rng.standard_normal((n, T, M, K)))
    logits = np.where(c[..., None], corr_logits, logits)
    p = np.exp(logits - logits.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)

    q = kappa * c + rng.standard_normal((n, T, M))            # quality reading
    return dict(z=z, change=change, c=c, p=p, q=q, logits=logits)


# ---------------------------------------------------------------- shared pieces
def calibrated_loglik(d, amps, sigma):
    """Per-channel scaled log-likelihood log s_m(k), s_m = K * p_tilde_m(k), with
    p_tilde the correctly tempered posterior (beta_m = a_m / sigma^2). Same input
    for every method, so comparisons are fair."""
    beta = np.asarray(amps, float) / sigma ** 2
    ll = beta[None, None, :, None] * d["logits"]
    ll -= ll.max(-1, keepdims=True)
    lp = ll - np.log(np.exp(ll).sum(-1, keepdims=True))
    K = lp.shape[-1]
    return lp + np.log(K)                                      # log s_m(k)


def corruption_posterior(q, kappa, base):
    """P(c=1 | q) for q ~ N(kappa*c, 1); kappa=0 gives the base rate."""
    logit = np.log(base / (1 - base)) + kappa * q - 0.5 * kappa ** 2
    return 1.0 / (1.0 + np.exp(-logit))


def transition(K, rho):
    A = np.full((K, K), rho / (K - 1))
    np.fill_diagonal(A, 1 - rho)
    return A


def forward(emis, A):
    """Causal HMM forward filter. emis: (n,T,K) positive likelihoods."""
    n, T, K = emis.shape
    out = np.empty_like(emis)
    b = np.full((n, K), 1.0 / K)
    for t in range(T):
        prior = b @ A if t > 0 else b
        b = prior * emis[:, t]
        b /= b.sum(-1, keepdims=True) + EPS
        out[:, t] = b
    return out


def smooth_ema(post, lam_t):
    """mu_t = (1 - g_t) mu_{t-1} + g_t post_t  (lam_t broadcastable to n,T)."""
    n, T, K = post.shape
    g = np.broadcast_to(lam_t, (n, T))
    mu = np.empty_like(post)
    m = post[:, 0].copy()
    mu[:, 0] = m
    for t in range(1, T):
        m = (1 - g[:, t, None]) * m + g[:, t, None] * post[:, t]
        mu[:, t] = m
    return mu


# --------------------------------------------------------------------- methods
def run_methods(d, amps, sigma, rho, kappa, base, params):
    K = d["p"].shape[-1]
    A = transition(K, rho)
    logs = calibrated_loglik(d, amps, sigma)                   # n,T,M,K
    pi = corruption_posterior(d["q"], kappa, base)             # n,T,M
    s = np.exp(logs)

    fused_log = logs.sum(2)
    fused_log -= fused_log.max(-1, keepdims=True)
    S = np.exp(fused_log)
    S /= S.mean(-1, keepdims=True)                             # scaled, mean 1
    raw = S / S.sum(-1, keepdims=True)                         # per-step posterior

    out = {"raw (no time)": raw, "HMM (fused)": forward(S, A)}
    out["EMA (fused)"] = smooth_ema(raw, params["ema_lam"])

    # BRD, vector form from the MELD v2 guide, driven by mean channel reliability
    r_bar = (1 - pi).mean(-1)
    psi = -np.log(np.maximum(r_bar, 1e-3))
    gain = params["brd_lc"] / (1 + params["brd_ls"] * psi)
    out["BRD (fused, ours-v1)"] = smooth_ema(raw, gain)

    # quality-gated single-stream HMM: eps-contamination of the FUSED likelihood
    pi_any = 1 - np.prod(1 - pi, axis=-1)
    out["Gated-HMM (fused)"] = forward((1 - pi_any[..., None]) * S + pi_any[..., None], A)

    # CAF: per-channel contamination, then product across channels, then HMM
    def caf(pi_m):
        e = np.prod((1 - pi_m[..., None]) * s + pi_m[..., None], axis=2)
        return forward(e, A)
    out["CAF (per-channel)"] = caf(pi)
    out["CAF w/o quality"] = caf(np.full_like(pi, base))
    out["Oracle (true c)"] = caf(d["c"].astype(float) * (1 - 1e-9))
    return out


# --------------------------------------------------------------------- metrics
def evaluate(d, belief, win=5, cap=10):
    z, change, c = d["z"], d["change"], d["c"]
    n, T = z.shape
    pred = belief.argmax(-1)
    correct = pred == z
    corrupted = c.any(-1)

    since = np.full((n, T), 10 ** 6)                          # steps since last change
    last = np.full(n, -10 ** 6)
    for t in range(T):
        last = np.where(change[:, t], t, last)
        since[:, t] = t - last
    changing = since < win

    cells = {
        "clean-stable": ~corrupted & ~changing,
        "corrupted-stable": corrupted & ~changing,
        "clean-changing": ~corrupted & changing,
        "corrupted-changing": corrupted & changing,
    }
    res = {k: float(correct[m].mean()) if m.any() else float("nan") for k, m in cells.items()}
    res["overall"] = float(correct[:, 1:].mean())

    # change-detection delay, split by whether a burst overlaps the change
    delays_clean, delays_corr = [], []
    ns, ts = np.nonzero(change)
    for i, t0 in zip(ns, ts):
        if t0 + cap >= T or change[i, t0 + 1:t0 + cap].any():
            continue
        hit = np.nonzero(pred[i, t0:t0 + cap] == z[i, t0])[0]
        dly = int(hit[0]) if hit.size else cap
        (delays_corr if corrupted[i, t0] else delays_clean).append(dly)
    res["delay|clean change"] = float(np.mean(delays_clean)) if delays_clean else float("nan")
    res["delay|corrupted change"] = float(np.mean(delays_corr)) if delays_corr else float("nan")

    # selective risk at 80% coverage using max-belief confidence
    conf = belief.max(-1)[:, 1:].ravel()
    err = (~correct[:, 1:]).ravel()
    thr = np.quantile(conf, 0.2)
    keep = conf >= thr
    res["risk@80%cov"] = float(err[keep].mean())
    return res


# -------------------------------------------------------------------- driver
SCENARIOS = {
    "S1  M=3, informative quality (kappa=2), 50% of changes co-occur with a burst":
        dict(amps=[2.5, 2.0, 1.5], kappa=2.0, couple=0.5, common_mode=False),
    "S2  M=3, UNinformative quality (kappa=0)":
        dict(amps=[2.5, 2.0, 1.5], kappa=0.0, couple=0.5, common_mode=False),
    "S3  M=1 single channel (theory: no escape)":
        dict(amps=[3.0], kappa=2.0, couple=0.5, common_mode=False),
    "S4  M=3, COMMON-MODE corruption (theory: back to M=1)":
        dict(amps=[2.5, 2.0, 1.5], kappa=2.0, couple=0.5, common_mode=True),
}


def tune(dev, cfg, base, common):
    """Grid-search EMA and BRD knobs on dev overall accuracy (fair tuning)."""
    best = {"ema_lam": 1.0, "brd_ls": 1.0, "brd_lc": 1.0}
    acc = lambda b: (b.argmax(-1) == dev["z"]).mean()
    raw_only = run_methods(dev, cfg["amps"], common["sigma"], common["rho"],
                           cfg["kappa"], base, dict(best))["raw (no time)"]
    best["ema_lam"] = max([0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
                          key=lambda l: acc(smooth_ema(raw_only, l)))
    pi = corruption_posterior(dev["q"], cfg["kappa"], base)
    psi = -np.log(np.maximum((1 - pi).mean(-1), 1e-3))
    grid = [(ls, lc) for ls in [0.5, 1, 2, 4, 8] for lc in [0.25, 0.5, 0.75, 1.0]]
    ls, lc = max(grid, key=lambda g: acc(smooth_ema(raw_only, g[1] / (1 + g[0] * psi))))
    best["brd_ls"], best["brd_lc"] = ls, lc
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--T", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()
    common = dict(K=4, sigma=1.0, rho=0.04, p_burst=0.03, burst_lens=[2, 4, 6])
    os.makedirs(args.out, exist_ok=True)
    all_res = {}

    for name, cfg in SCENARIOS.items():
        per_seed = []
        for seed in range(args.seeds):
            rng = np.random.default_rng(1000 + seed)
            gen = lambda n: generate(n, args.T, common["K"], cfg["amps"], common["sigma"],
                                     common["rho"], common["p_burst"], common["burst_lens"],
                                     cfg["kappa"], cfg["couple"], cfg["common_mode"], rng)
            dev, test = gen(1000), gen(args.n)
            base = float(np.clip(dev["c"].mean(), 1e-3, 0.5))
            params = tune(dev, cfg, base, common)
            beliefs = run_methods(test, cfg["amps"], common["sigma"], common["rho"],
                                  cfg["kappa"], base, params)
            per_seed.append({m: evaluate(test, b) for m, b in beliefs.items()})
        methods = per_seed[0].keys()
        metrics = per_seed[0][next(iter(methods))].keys()
        agg = {m: {k: (float(np.mean([s[m][k] for s in per_seed])),
                       float(np.std([s[m][k] for s in per_seed]))) for k in metrics}
               for m in methods}
        all_res[name] = agg

        cols = ["clean-stable", "corrupted-stable", "clean-changing", "corrupted-changing",
                "overall", "delay|clean change", "delay|corrupted change", "risk@80%cov"]
        print(f"\n=== {name}")
        print(f"{'method':<22}" + "".join(f"{c[:16]:>18}" for c in cols))
        for m in methods:
            row = "".join(f"{agg[m][c][0]:>12.3f}±{agg[m][c][1]:<5.3f}" for c in cols)
            print(f"{m:<22}{row}")

    with open(os.path.join(args.out, "synth_results.json"), "w") as f:
        json.dump(all_res, f, indent=1)
    print(f"\nSaved {os.path.join(args.out, 'synth_results.json')}")


if __name__ == "__main__":
    main()
