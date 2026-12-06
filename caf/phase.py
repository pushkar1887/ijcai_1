"""
Two checks of the 'quality turns errors into erasures' theory.

Part A  Space diversity (one time step, no temporal help).
        M channels; e channels are silent ERRORS (corrupted, unflagged, all mimic the
        same wrong class b); s channels are flagged ERASURES (corrupted, flagged).
        Prediction (repetition-code decoding with n = M - s unflagged channels):
          2e + s <  M  -> correctable
          ties / beyond -> a decoder can at best detect (abstain), else it miscorrects.
        A gated *fused* filter turns ONE flag into M erasures (it discards everything).

Part B  Time diversity with one channel (M = 1) vs. three (M = 3).
        H_chg: real change a->b, all channels clean.
        H_cor: no change, channel 0 mimics b for L steps.
        Theorem (Le Cam): for any decoder, at lag j < L,
             P_cor(say b) + P_chg(miss b) >= 1 - TV_j,
        TV_j = 2*Phi(kappa*sqrt(j+1)/2) - 1 is the TV between the quality readings.
        We sweep each filter's knob and report the best 'advantage' 1 - miss - accept,
        which must stay <= TV_j for M = 1.  With M = 3 the clean channels break the wall.

Part C  Syndromes (label-free parity checks), no quality signal at all.
        sigma_t^m = log p(o^m | o^-m) / p(o^m) = log sum_k post_{-m}(k) s^m(k)   (pointwise MI).
        exp(-sigma) is the likelihood ratio 'channel m is an independent mimic' vs 'clean',
        so CUSUM on -sigma is an e-detector with ARL >= e^h under H0, whatever the world does.
        z_t is redrawn every step, so the WORLD CHANGES ~75% of steps: the syndrome must ignore it.
        Predictions: drift under H0 = -I(o^m; o^-m); under a mimic = +Lautum L(o^m; o^-m);
        delay ~ h / L; M = 2 detects but cannot isolate (PMI is symmetric); M >= 3 isolates;
        a consistent all-channel fault (a 'codeword error') is undetectable.
        C2: channels also share a nuisance u_t (physical common cause, not part of z).
        A parity check on the physical latent adds Lautum and cuts the delay.
        C3: the shared physical latent now moves smoothly in time (AR(1), coefficient phi).
        Compare a 'static' syndrome (same-time channels only, marginal alternative) with a
        leave-one-channel-out KALMAN syndrome (null = Kalman predictive given all past data and
        the other channels now; alternative = channel 0's own Kalman predictive). Only the
        Kalman version is an exact e-process under temporal dependence.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth import corruption_posterior, forward, transition  # noqa: E402

K, AMP, SIG = 4, 4.0, 1.0


def scaled_lik(logits, amp=AMP, sigma=SIG):
    beta = amp / sigma ** 2
    ll = beta * logits
    ll -= ll.max(-1, keepdims=True)
    p = np.exp(ll)
    p /= p.sum(-1, keepdims=True)
    return K * p                                             # mean over classes = 1


def part_a(rng, n=20000, tau=0.9, Ms=(2, 3, 5)):
    """Returns a list of per-(M, e, s) result dicts (also printed)."""
    print("\nPART A  space diversity: e silent errors, s flagged erasures, M channels")
    print(f"{'M':>2} {'e':>2} {'s':>2} {'2e+s<M':>7} | {'ERASE acc':>9} {'abst':>6} {'wrong-emit':>10}"
          f" | {'PoE acc':>7} | {'gated-fused acc':>15} {'abst':>6}")
    rows = []
    for M in Ms:
        for e in range(0, M + 1):
            for s in range(0, M + 1 - e):
                if e == 0 and s == 0:
                    continue
                z = rng.integers(K, size=n)
                b = (z + rng.integers(1, K, size=n)) % K
                target = np.repeat(z[:, None], M, 1)
                target[:, :e + s] = b[:, None]               # errors and erasures mimic b
                logits = AMP * np.eye(K)[target] + SIG * rng.standard_normal((n, M, K))
                s_m = scaled_lik(logits)
                pi = np.full((n, M), 0.05)
                pi[:, e:e + s] = 0.999                       # flagged channels
                # ERASE: per-channel contamination
                post = np.prod((1 - pi[..., None]) * s_m + pi[..., None], axis=1)
                post /= post.sum(-1, keepdims=True)
                emit = post.max(-1) >= tau
                ok = post.argmax(-1) == z
                # PoE ignores flags
                poe = np.prod(s_m, axis=1)
                poe_ok = poe.argmax(-1) == z
                # gated fused: any flag -> discard the whole fused observation
                any_flag = s > 0
                g_abst = 1.0 if any_flag else float((poe / poe.sum(-1, keepdims=True)).max(-1).__lt__(tau).mean())
                g_acc = 1.0 / K if any_flag else float(poe_ok.mean())
                pred = "yes" if 2 * e + s < M else ("tie" if 2 * e + s == M else "no")
                print(f"{M:>2} {e:>2} {s:>2} {pred:>7} | {ok.mean():>9.3f} {1 - emit.mean():>6.3f}"
                      f" {(emit & ~ok).mean():>10.3f} | {poe_ok.mean():>7.3f} | {g_acc:>15.3f} {g_abst:>6.3f}")
                rows.append(dict(M=M, e=e, s=s, pred=pred, acc=float(ok.mean()), abstain=float(1 - emit.mean()),
                                 correct_emit=float((emit & ok).mean()), wrong_emit=float((emit & ~ok).mean()),
                                 poe_acc=float(poe_ok.mean()), gated_acc=float(g_acc), gated_abstain=float(g_abst)))
    return rows


def part_b(rng, n=6000, T=30, s0=10):
    """Returns a list of per-(M, kappa, lag) dicts for lags 0..L-1 (prints lags 0, 2, 5 only)."""
    rows = []
    print("\nPART B  time diversity: best advantage (1 - miss - false-accept) at lag j; "
          "Le Cam bound for M=1 is TV_j")
    rho = 0.05
    A = transition(K, rho)
    Phi = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    print(f"{'M':>2} {'kappa':>5} {'L':>2} {'lag':>3} | {'TV bound':>8} | {'best gated/ERASE':>16}"
          f" {'best EMA':>9}")
    for M in (1, 3):
        for kappa in (0.0, 2.0):
            for L in (6,):
                a = rng.integers(K, size=n)
                b = (a + rng.integers(1, K, size=n)) % K
                def make(hyp):
                    tgt = np.repeat(a[:, None, None], T, 1).repeat(M, 2)
                    c = np.zeros((n, T, M), bool)
                    if hyp == "chg":
                        tgt[:, s0:, :] = b[:, None, None]
                    else:
                        tgt[:, s0:s0 + L, 0] = b[:, None]
                        c[:, s0:s0 + L, 0] = True
                    logits = AMP * np.eye(K)[tgt] + SIG * rng.standard_normal((n, T, M, K))
                    q = kappa * c + rng.standard_normal((n, T, M))
                    return scaled_lik(logits), q
                S_chg, q_chg = make("chg")
                S_cor, q_cor = make("cor")
                best = {}
                for base in [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99]:
                    for name, S, q in (("chg", S_chg, q_chg), ("cor", S_cor, q_cor)):
                        pi = corruption_posterior(q, kappa, base)
                        e = np.prod((1 - pi[..., None]) * S + pi[..., None], axis=2)
                        bel = forward(e, A)
                        best.setdefault(("erase", base), {})[name] = bel.argmax(-1)
                for lam in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
                    for name, S in (("chg", S_chg), ("cor", S_cor)):
                        fused = np.prod(S, axis=2)
                        fused /= fused.sum(-1, keepdims=True)
                        mu = fused[:, 0].copy()
                        out = np.empty(fused.shape[:2], int)
                        for t in range(T):
                            mu = (1 - lam) * mu + lam * fused[:, t]
                            out[:, t] = mu.argmax(-1)
                        best.setdefault(("ema", lam), {})[name] = out
                for j in range(L):
                    t = s0 + j
                    tv = 2 * Phi(kappa * math.sqrt(j + 1) / 2) - 1
                    def adv(kind):
                        vals = []
                        for (k2, _), d in best.items():
                            if k2 != kind:
                                continue
                            miss = (d["chg"][:, t] != b).mean()
                            acc = (d["cor"][:, t] == b).mean()
                            vals.append(1 - miss - acc)
                        return max(vals)
                    rows.append(dict(M=M, kappa=kappa, L=L, lag=j, tv=float(tv) if M == 1 else None,
                                     erase=float(adv("erase")), ema=float(adv("ema"))))
                    if j in (0, 2, 5):
                        print(f"{M:>2} {kappa:>5.1f} {L:>2} {j:>3} | {tv:>8.3f} | {adv('erase'):>16.3f}"
                              f" {adv('ema'):>9.3f}")
    return rows


def _z_syndromes(S):
    """sigma[:, m] = log sum_k post_{-m}(k) S[:, m, k]; S has mean 1 over classes (uniform prior)."""
    logS = np.log(S)
    loo = logS.sum(1, keepdims=True) - logS                  # log prod_{j != m} s^j
    loo -= loo.max(-1, keepdims=True)
    post = np.exp(loo)
    post /= post.sum(-1, keepdims=True)
    return np.log((post * S).sum(-1))


def _u_syndromes(ybar, tau2, v):
    """Gaussian parity check on the shared nuisance: ybar^m = u + eps^m, u~N(0,tau2), eps~N(0,v)."""
    M = ybar.shape[1]
    prec = 1.0 / tau2 + (M - 1) / v
    mu = (ybar.sum(1, keepdims=True) - ybar) / v / prec
    vc, vm = 1.0 / prec + v, tau2 + v
    return (-0.5 * np.log(vc) - 0.5 * (ybar - mu) ** 2 / vc) - (-0.5 * np.log(vm) - 0.5 * ybar ** 2 / vm)


def _syndrome_step(rng, n, M, a, hyp, tau=0.0, use_u=True):
    z = rng.integers(K, size=n)
    tgt = np.repeat(z[:, None], M, 1)
    u = np.repeat((tau * rng.standard_normal(n))[:, None], M, 1)
    if hyp == "mimic":            # channel 0 is a plausible stream from another time
        tgt[:, 0] = rng.integers(K, size=n)
        u[:, 0] = tau * rng.standard_normal(n)
    elif hyp == "codeword":       # every channel shows the same wrong state
        tgt[:] = ((z + rng.integers(1, K, size=n)) % K)[:, None]
    o = a * np.eye(K)[tgt] + u[..., None] + SIG * rng.standard_normal((n, M, K))
    sig = _z_syndromes(scaled_lik(o, amp=a))                  # softmax ignores the shared offset u
    if tau > 0 and use_u:
        sig = sig + _u_syndromes(o.mean(-1) - a / K, tau ** 2, SIG ** 2 / K)
    return sig


def _cusum(rng, n, M, a, hyp, h, Tmax, tau=0.0, use_u=True):
    W = np.zeros((n, M))
    first = np.full((n, M), Tmax + 1)
    for t in range(1, Tmax + 1):
        W = np.maximum(0.0, W - _syndrome_step(rng, n, M, a, hyp, tau, use_u))
        first[(W >= h) & (first > Tmax)] = t
        if hyp == "mimic" and (first[:, 0] <= Tmax).all():
            break
    tmin = first.min(1, keepdims=True)
    tie = (first == tmin).sum(1) > 1
    iso = (first.argmin(1) == 0) & ~tie
    return first, iso.mean(), tie.mean()


def part_c(rng, n=2000, h=math.log(100), Tmax=3000):
    rows = []
    print(f"\nPART C  syndromes without quality signals; CUSUM threshold h = {h:.2f} (ARL >= e^h = {math.exp(h):.0f})")
    print(f"{'M':>2} {'a':>4} | {'I (H0 drift)':>12} {'Lautum D':>9} | {'H0 ARL ch0':>10} {'H0 ARL any':>10}"
          f" | {'delay':>6} {'h/D':>6} | {'isolate':>7} {'tie':>5} | {'codeword: alarm<=Tmax':>21}")
    for a in (1.0, 2.0):
        for M in (2, 3, 5):
            big = 100000
            I = _syndrome_step(rng, big, M, a, "clean")[:, 0].mean()
            D = -_syndrome_step(rng, big, M, a, "mimic")[:, 0].mean()
            f0, _, _ = _cusum(rng, n, M, a, "clean", h, Tmax)
            f1, iso, tie = _cusum(rng, n, M, a, "mimic", h, Tmax)
            fc, _, _ = _cusum(rng, n, M, a, "codeword", h, Tmax)
            print(f"{M:>2} {a:>4.1f} | {I:>12.3f} {D:>9.3f} | {np.minimum(f0[:, 0], Tmax).mean():>10.0f}"
                  f" {np.minimum(f0.min(1), Tmax).mean():>10.0f} | {f1[:, 0].mean():>6.1f} {h / D:>6.1f}"
                  f" | {iso:>7.3f} {tie:>5.3f} | {(fc.min(1) <= Tmax).mean():>9.3f}"
                  f" (H0: {(f0.min(1) <= Tmax).mean():.3f})")
            rows.append(dict(part="C", M=M, a=a, rho=None, h=h, MI=float(I), L=float(D),
                             arl_ch0=float(np.minimum(f0[:, 0], Tmax).mean()),
                             delay=float(f1[:, 0].mean()), isolate=float(iso), tie=float(tie)))
    print("\nPART C2  shared physical nuisance u (tau = 1): parity on the task latent z vs on (z, u); M = 3, a = 1")
    M, a, tau = 3, 1.0, 1.0
    for use_u, name in ((False, "z-syndrome only"), (True, "z + u syndrome")):
        D = -_syndrome_step(rng, 100000, M, a, "mimic", tau, use_u)[:, 0].mean()
        f0, _, _ = _cusum(rng, n, M, a, "clean", h, Tmax, tau, use_u)
        f1, iso, _ = _cusum(rng, n, M, a, "mimic", h, Tmax, tau, use_u)
        print(f"  {name:<16} Lautum D = {D:.3f}  delay = {f1[:, 0].mean():5.1f} (h/D = {h / D:5.1f})"
              f"  isolate = {iso:.3f}  H0 ARL ch0 = {np.minimum(f0[:, 0], Tmax).mean():.0f}")
        rows.append(dict(part="C2", M=M, a=a, rho=None, h=h, L=float(D), use_u=use_u,
                         delay=float(f1[:, 0].mean()), isolate=float(iso),
                         arl_ch0=float(np.minimum(f0[:, 0], Tmax).mean())))
    return rows


def _sticky(rho):
    A = np.full((K, K), rho / (K - 1))
    np.fill_diagonal(A, 1.0 - rho)
    return A


def _markov_paths(rng, n, T, rho):
    z = np.empty((n, T), int)
    z[:, 0] = rng.integers(K, size=n)
    for t in range(1, T):
        sw = rng.random(n) < rho
        z[:, t] = np.where(sw, (z[:, t - 1] + rng.integers(1, K, size=n)) % K, z[:, t - 1])
    return z


def markov_run(rng, n, M, a, rho, hyp, T0, T, hs, rate_window=400):
    """Exact syndromes for persistent (Markov) states, plan T3 definition:
        sigma_t^m = log p(o_t^m | o_t^-m, all past) - log p(o_t^m | own past)
    null predictive = forward filter over all channels' past + the other channels now;
    alternative     = channel m's own forward filter (an independent copy of the process).
    Clean before T0. From T0: 'clean', 'mimic' (channel 0 shows an independent Markov path, i.e.
    a plausible stream from another time) or 'codeword' (every channel shows the same independent
    path). The CUSUM on -sigma is reset to 0 at T0 (worst-case / Lorden delay); alarms are counted
    from T0. Returns first alarm step relative to T0, shape (len(hs), n, M) (T - T0 + 1 = never),
    and a dict of rates over [T0, T0 + rate_window) for channel 0:
      L_cond : mean of -sigma (the conditional Lautum rate, averaged over all steps),
      L_diff : mean of -sigma over steps where the shown state differs from the true state,
      frac_diff : fraction of steps where it differs (a mimic showing the true state is, at the
                  task level, a consistent fault and yields no evidence).
    """
    A = _sticky(rho)
    z = _markov_paths(rng, n, T, rho)
    w = _markov_paths(rng, n, T, rho)
    tgt = np.repeat(z[:, :, None], M, 2)
    if hyp == "mimic":
        tgt[:, T0:, 0] = w[:, T0:]
    elif hyp == "codeword":
        tgt[:, T0:, :] = w[:, T0:, None]
    b = np.full((n, K), 1.0 / K)
    bo = np.full((n, M, K), 1.0 / K)
    W = np.zeros((n, M))
    hs = np.asarray(hs, float)
    first = np.full((len(hs), n, M), T - T0 + 1)
    acc, cnt, acc_d, cnt_d = 0.0, 0, 0.0, 0
    for t in range(T):
        o = a * np.eye(K)[tgt[:, t]] + SIG * rng.standard_normal((n, M, K))
        s = scaled_lik(o, amp=a)
        pred = b @ A if t > 0 else b
        pred_o = bo @ A if t > 0 else bo
        logs = np.log(s)
        loo = np.log(pred)[:, None, :] + logs.sum(1, keepdims=True) - logs
        loo -= loo.max(-1, keepdims=True)
        post = np.exp(loo)
        post /= post.sum(-1, keepdims=True)
        sig = np.log((post * s).sum(-1)) - np.log((pred_o * s).sum(-1))
        b = pred * np.prod(s, axis=1)
        b /= b.sum(-1, keepdims=True)
        bo = pred_o * s
        bo /= bo.sum(-1, keepdims=True)
        if t == T0:
            W[:] = 0.0
        W = np.maximum(0.0, W - sig)
        if t >= T0:
            rel = t - T0 + 1
            hit = (W[None] >= hs[:, None, None]) & (first > T - T0)
            first[hit] = rel
            if t < T0 + rate_window:
                acc += float(-sig[:, 0].sum())
                cnt += n
                diff = tgt[:, t, 0] != z[:, t]
                acc_d += float(-sig[diff, 0].sum())
                cnt_d += int(diff.sum())
    rates = {"L_cond": acc / cnt if cnt else float("nan"),
             "L_diff": acc_d / cnt_d if cnt_d else float("nan"),
             "frac_diff": cnt_d / cnt if cnt else float("nan")}
    return first, rates


def part_c4(rng, Ms=(3,), amps=(1.0,), rhos=(0.01, 0.05, 0.2), hs=(math.log(100),), n=400,
            T0=200, horizon=1500, T_arl=3000, verbose=True):
    """T3 with persistent states: ARL >= e^h, delay vs h / L_cond, isolation, codeword blindness.
    Returns a list of dicts, one per (M, a, rho, h)."""
    rows = []
    if verbose:
        print(f"\nPART C4  persistent (Markov) states, exact predictive; CUSUM reset at fault onset")
        print("  first-order law: delay = h / L_cond + C (Lai: h/L + O(1)); C grows with state persistence."
              " Test: slope d(delay)/dh = 1/L_cond")
        print(f"{'M':>2} {'a':>4} {'rho':>5} {'h':>5} | {'ARL':>6} {'>=e^h':>5} | {'L_cond':>6} {'L_diff':>6}"
              f" | {'delay':>6} {'h/L':>6} {'ratio':>5} {'C=d-h/L':>7} | {'isolate':>7} | {'codeword':>8} {'clean':>6}")
    for M in Ms:
        for a in amps:
            for rho in rhos:
                f0, _ = markov_run(rng, n, M, a, rho, "clean", 0, T_arl, hs)
                f1, r = markov_run(rng, n, M, a, rho, "mimic", T0, T0 + horizon, hs)
                fc, _ = markov_run(rng, n, M, a, rho, "codeword", T0, T0 + 500, hs)
                fk, _ = markov_run(rng, n, M, a, rho, "clean", T0, T0 + 500, hs)
                for i, h in enumerate(hs):
                    arl = float(np.minimum(f0[i].min(1), T_arl).mean())        # any channel, capped
                    d = f1[i][:, 0]
                    first_ch = f1[i].argmin(1)
                    tie = (f1[i] == f1[i].min(1, keepdims=True)).sum(1) > 1
                    alarmed = f1[i].min(1) <= horizon
                    iso = float(((first_ch == 0) & ~tie & alarmed).sum() / max(1, alarmed.sum()))
                    row = dict(part="C4", M=M, a=a, rho=rho, h=float(h), arl_any=arl,
                               arl_censored=float((f0[i].min(1) > T_arl).mean()), **r,
                               delay=float(np.minimum(d, horizon).mean()),
                               delay_median=float(np.median(np.minimum(d, horizon))),
                               detected=float((d <= horizon).mean()),
                               isolate=iso, codeword_alarm=float((fc[i].min(1) <= 500).mean()),
                               clean_alarm=float((fk[i].min(1) <= 500).mean()))
                    row["pred"] = h / r["L_cond"]
                    row["ratio"] = row["delay"] / row["pred"]
                    row["intercept"] = row["delay"] - row["pred"]
                    rows.append(row)
                    if verbose:
                        print(f"{M:>2} {a:>4.1f} {rho:>5.2f} {h:>5.2f} | {arl:>6.0f} {str(arl >= math.exp(h)):>5} |"
                              f" {r['L_cond']:>6.3f} {r['L_diff']:>6.3f} | {row['delay']:>6.1f} {row['pred']:>6.1f}"
                              f" {row['ratio']:>5.2f} {row['intercept']:>7.1f} | {iso:>7.3f} |"
                              f" {row['codeword_alarm']:>8.3f} {row['clean_alarm']:>6.3f}")
                if len(hs) >= 2:
                    cfg = rows[-len(hs):]
                    slope = float(np.polyfit([c["h"] for c in cfg], [c["delay"] for c in cfg], 1)[0])
                    for c in cfg:
                        c["slope"], c["slope_ratio"] = slope, slope * c["L_cond"]
                    if verbose:
                        print(f"{'':>20}slope d(delay)/dh = {slope:.2f}  vs 1/L_cond = {1 / cfg[0]['L_cond']:.2f}"
                              f"  -> ratio {slope * cfg[0]['L_cond']:.2f}")
    return rows


def _lognorm(x, mean, var):
    return -0.5 * np.log(2 * np.pi * var) - 0.5 * (x - mean) ** 2 / var


def _kalman_run(rng, n, M, phi, hyp, h, Tmax, tau2=1.0, v=0.25):
    """Shared AR(1) latent u_t seen by M channels as y^m = u + noise(v). Channel 0 is tested.
    Returns first-alarm times (n, 2): column 0 = static syndrome, column 1 = Kalman syndrome."""
    q = tau2 * (1 - phi ** 2)
    u = np.sqrt(tau2) * rng.standard_normal(n)
    u0 = np.sqrt(tau2) * rng.standard_normal(n)           # independent path, used by a mimic
    m, P = np.zeros(n), tau2                               # full filter (null model: u shared)
    m0, P0 = np.zeros(n), tau2                             # channel 0's own filter (alternative)
    W = np.zeros((n, 2))
    first = np.full((n, 2), Tmax + 1)
    for t in range(1, Tmax + 1):
        if t > 1:
            u = phi * u + np.sqrt(q) * rng.standard_normal(n)
            u0 = phi * u0 + np.sqrt(q) * rng.standard_normal(n)
        y = u[:, None] + np.sqrt(v) * rng.standard_normal((n, M))
        if hyp == "mimic":
            y[:, 0] = u0 + np.sqrt(v) * rng.standard_normal(n)
        others = y[:, 1:].sum(1)
        # static syndrome: same-time channels only, stationary marginal as the alternative
        Ps = 1.0 / (1.0 / tau2 + (M - 1) / v)
        sig_s = _lognorm(y[:, 0], Ps * others / v, Ps + v) - _lognorm(y[:, 0], 0.0, tau2 + v)
        # Kalman syndrome: predict, update with the other channels, then score channel 0
        m_pr, P_pr = phi * m, phi ** 2 * P + q
        Po = 1.0 / (1.0 / P_pr + (M - 1) / v)
        mo = Po * (m_pr / P_pr + others / v)
        m0_pr, P0_pr = phi * m0, phi ** 2 * P0 + q
        sig_k = _lognorm(y[:, 0], mo, Po + v) - _lognorm(y[:, 0], m0_pr, P0_pr + v)
        # finish both filter updates with channel 0
        P = 1.0 / (1.0 / Po + 1.0 / v)
        m = P * (mo / Po + y[:, 0] / v)
        P0 = 1.0 / (1.0 / P0_pr + 1.0 / v)
        m0 = P0 * (m0_pr / P0_pr + y[:, 0] / v)
        W = np.maximum(0.0, W - np.stack([sig_s, sig_k], 1))
        first[(W >= h) & (first > Tmax)] = t
        if hyp == "mimic" and (first <= Tmax).all():
            break
    return first


def part_c3(rng, n=2000, h=math.log(100), Tmax=3000, M=3):
    print(f"\nPART C3  smooth physical latent (AR(1)): static vs leave-one-out Kalman syndrome; M = {M},"
          f" h = {h:.2f} (ARL must be >= {math.exp(h):.0f})")
    print(f"{'phi':>5} | {'static ARL':>10} {'static delay':>12} | {'Kalman ARL':>10} {'Kalman delay':>12}")
    for phi in (0.0, 0.9, 0.99):
        f0 = _kalman_run(rng, n, M, phi, "clean", h, Tmax)
        f1 = _kalman_run(rng, n, M, phi, "mimic", h, Tmax)
        arl = np.minimum(f0, Tmax).mean(0)
        dly = np.minimum(f1, Tmax).mean(0)
        print(f"{phi:>5.2f} | {arl[0]:>10.0f} {dly[0]:>12.1f} | {arl[1]:>10.0f} {dly[1]:>12.1f}")


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    if "--c3" in sys.argv:
        part_c3(rng)
        sys.exit()
    if "--c4" in sys.argv:
        part_c4(rng)
        sys.exit()
    part_a(rng)
    part_b(rng)
    part_c(rng)
    part_c3(rng)
    part_c4(rng)
