"""R4-A (plan 5.13): does a sensor play back its own past? The same check in every field.

One stream x (n, C) per signal (C = 1 or 3 axes), window length L samples. The signal is averaged over blocks of k = max(1, L // 32) samples,
taken at every start, so a copy at any lag lines up exactly; a window has P = L // k blocks.
    D(t0, s)   root mean square, over the window's blocks and the axes, of the difference between the window that starts at t0 and the
               stretch that starts at s, for every s with s + L <= t0 (a left matrix profile: Yeh et al. 2016, Zhu et al. 2017)
    d1, s1     the best match among the stretches that end at least one window before the window (s + 2L <= t0)
    d2, s2     the best match among all stretches before the window (s + L <= t0) with |s - s1| >= ceil(L / 4), the matrix profile's
               exclusion zone. The stretch just before the window (lag in [L, 2L)) can be a second match but never the best: a signal that
               has just moved somewhere new is not a copy of its own first window there (amended 2026-12-25, before any sweep).
    c          -log max(d1 / d2, 1e-3) (best over second best, Lowe 2004), at least 0 (d1 > d2 is possible and means no evidence); 0 without
               a best or a second match, or if d2 is zero up to rounding
    v          synchronised: every signal of another sensor that repeats at the same start, a = -log max(D'(s1) / d2', 1e-3), takes its share
               off, v = max(0, c - max(0, largest a)): a moment that the whole system repeats counts for nobody.
Only samples before the window are used. The search runs on dot products (float32 by phase for long streams, float64 for short ones); every
distance that is reported is recomputed from the samples in float64, so an exact copy gives d1 = 0 and the cap c = log 1000.
"""
from __future__ import annotations

import numpy as np

RATIO = 1e-3                                                                # smallest ratio d1 / d2: the cap of c is log 1000
CAP = -np.log(RATIO)
KEYS = ("d1", "s1", "d2", "s2", "tol")


def blocks(L):
    """Samples per block and blocks per window."""
    k = max(1, L // 32)
    return k, L // k


def ffill(x):
    """(n,) or (n, C) -> (n, C) float: a missing sample carries the last reading, per channel; leading ones take the first reading; a channel
    without any reading is 0."""
    x = np.array(x, float)
    x = x[:, None] if x.ndim == 1 else x
    bad = np.isnan(x)
    if not bad.any():
        return x
    i = np.where(bad, -1, np.arange(len(x))[:, None])
    np.maximum.accumulate(i, 0, out=i)
    i = np.where(i < 0, (~bad).argmax(0)[None], i)
    x = np.take_along_axis(x, i, 0)
    x[:, bad.all(0)] = 0.0
    return x


def means(x, k):
    """Mean of every k consecutive samples along the time axis (-2), at every start (cumulative sums, float64)."""
    if k == 1:
        return x
    c = np.cumsum(x, -2)
    c = np.concatenate([np.zeros_like(c[..., :1, :]), c], -2)
    return (c[..., k:, :] - c[..., :-k, :]) / k


def _at(x, t, k, P):
    """Block means (R, q, P, C) of x (R, n, C) for the stretches that start at t (R, q), from the samples themselves, so equal samples give
    equal means (an exact copy: distance 0)."""
    i = np.asarray(t)[..., None] + np.arange(P * k)
    w = x[np.arange(len(x))[:, None, None], i]
    return w.reshape(*i.shape[:2], P, k, x.shape[-1]).mean(-2)


def _d(a, b):
    return np.sqrt(((a - b) ** 2).mean((-2, -1)))


def dist(x, L, t0, s):
    """Exact D(t0, s) of one stream x (n,) or (n, C), for arrays of window starts t0 and match starts s."""
    x = np.asarray(x, float)
    x = (x[:, None] if x.ndim == 1 else x)[None]
    k, P = blocks(L)
    return _d(_at(x, np.atleast_1d(t0)[None], k, P), _at(x, np.atleast_1d(s)[None], k, P))[0]


# ---------------------------------------------------------------------------------------------- the search
def search(x, L, starts, fast=None, chunk=64):
    """Best match (s + 2L <= t0) and second match (s + L <= t0, off the zone of the best) in its own past of every window of x that starts at
    `starts`. x: (n,) or (n, C) one stream, or (S, n, C) several streams of one length with the same starts. fast: float32 dot products by
    phase (the default for one long stream); otherwise float64 dot products of all candidates at once.
    Returns {d1, s1, d2, s2, tol}, arrays (len(starts),) or (S, len(starts)); s = -1 and d = NaN where there is no such match; tol: below it
    a distance is zero up to rounding (1e-9 times the RMS of the window's block means, at least 1e-9)."""
    x = np.asarray(x, float)
    one = x.ndim < 3
    X = (x[:, None] if x.ndim == 1 else x)[None] if one else x
    t = np.asarray(starts, int).ravel()
    k, P = blocks(L)
    S, n, C = X.shape
    if len(t) and (t.min() < 0 or t.max() + P * k > n):
        raise ValueError(f"a window [t, t + {P * k}) lies outside the stream of {n} samples")
    if fast is None:                                                        # float64 candidate matrix over 64 MB, or over 4 MB with blocks
        fast = one and (n * P * C * 8 > 2 ** 26 or (k > 1 and n * P * C * 8 > 2 ** 22))
    if fast and not one:
        raise ValueError("the float32 search takes one stream at a time")
    e = -(-L // 4)
    s1, s2 = _fast(X[0], L, t, k, P, e, chunk) if fast else _exact(X, L, t, k, P, e)
    Bq = _at(X, np.broadcast_to(t, (S, len(t))), k, P)
    with np.errstate(invalid="ignore"):
        d1 = np.where(s1 >= 0, _d(Bq, _at(X, np.maximum(s1, 0), k, P)), np.nan)
        d2 = np.where(s2 >= 0, _d(Bq, _at(X, np.maximum(s2, 0), k, P)), np.nan)
    out = dict(d1=d1, s1=s1, d2=d2, s2=s2, tol=1e-9 * np.maximum(1.0, np.sqrt((Bq ** 2).mean((-2, -1)))))
    return {a: v[0] for a, v in out.items()} if one else out


def _exact(X, L, t, k, P, e, mem=2 ** 26):
    """(s1, s2) (S, q) for short streams X (S, n, C): float64 dot products against every candidate, a block of streams at a time."""
    S, n, C = X.shape
    s1, s2 = np.full((S, len(t)), -1), np.full((S, len(t)), -1)
    top = int(t.max(initial=-1)) - L                                        # last start any window may be compared with
    if top < 0:
        return s1, s2
    s, off = np.arange(top + 1), k * np.arange(P)
    late = s[None] > (t - L)[:, None]                                       # (q, candidates) not wholly before the window
    near = s[None] > (t - 2 * L)[:, None]                                   #   or too near it to be the best match
    step = max(1, mem // ((top + 1) * (P * C + 3 * len(t)) * 8))
    for a in range(0, S, step):
        x = X[a:a + step]
        m = means(x - x[:, :1], k)                                          # centred: the distance does not change, the sums lose less
        q = m[:, t[:, None] + off].reshape(len(x), len(t), -1)
        c = m[:, s[:, None] + off].reshape(len(x), len(s), -1)
        D = (q ** 2).sum(-1)[..., None] + (c ** 2).sum(-1)[:, None] - 2 * q @ c.transpose(0, 2, 1)
        D[:, late] = np.inf
        B = np.where(near, np.inf, D)                                       # the best match ends a window before the window or earlier
        i = B.argmin(-1)
        ok = np.isfinite(np.take_along_axis(B, i[..., None], -1)[..., 0])
        D[np.abs(s - i[..., None]) < e] = np.inf                            # the second: any stretch before the window, off the zone
        j = D.argmin(-1)
        ok2 = ok & np.isfinite(np.take_along_axis(D, j[..., None], -1)[..., 0])
        s1[a:a + step], s2[a:a + step] = np.where(ok, i, -1), np.where(ok2, j, -1)
    return s1, s2


def _fast(x, L, t, k, P, e, chunk):
    """(s1, s2) (1, q) for one long stream x (n, C). Candidates are split by phase (start mod k): phase j is the block-mean series m[j::k]
    with sliding windows of P, so every distance is a float32 dot product (q.c - |c|^2 / 2, one matrix product per phase and chunk of
    windows). The best of every phase is then measured exactly, which settles near ties between neighbouring starts (always other phases)."""
    n, C = x.shape
    s1, s2 = np.full(len(t), -1), np.full(len(t), -1)
    top = int(t.max(initial=-1)) - L
    if top < 0:
        return s1[None], s2[None]
    m = means(x - np.median(x[:L], 0), k).astype(np.float32)                # centred by the first window: the same for any stretch after it
    A = []
    for j in range(min(k, top + 1)):
        u = m[j::k]
        R = min((top - j) // k + 1, len(u) - P + 1)
        W = np.empty((R, P * C + 1), np.float32)
        V = W[:, :-1].reshape(R, P, C)                                      # a view: the windows are written straight into W
        assert np.shares_memory(V, W)
        V[...] = np.lib.stride_tricks.sliding_window_view(u[:R + P - 1], P, axis=0).transpose(0, 2, 1)
        c = np.r_[0.0, np.cumsum((u[:R + P - 1].astype(np.float64) ** 2).sum(1))]
        W[:, -1] = -0.5 * (c[P:P + R] - c[:R])                              # |c|^2 of every window, by running sums
        A.append(W)
    o = np.argsort(t, kind="stable")
    Q = np.concatenate([m[t[o][:, None] + k * np.arange(P)].reshape(len(t), P * C), np.ones((len(t), 1), np.float32)], 1)
    x1 = x[None]
    for a in range(0, len(t), chunk):
        i, tc = o[a:a + chunk], t[o[a:a + chunk]]
        G, band = [], []
        for j, Aj in enumerate(A):
            lim = np.maximum((tc - L - j) // k + 1, 0)                     # phase-j candidates wholly before each window,
            near = np.maximum((tc - 2 * L - j) // k + 1, 0)                #   the first `near` of them may also be the best match
            g = Q[a:a + chunk] @ Aj[:lim.max()].T
            for r in np.flatnonzero(lim < g.shape[1]):
                g[r, lim[r]:] = -np.inf
            band.append([(r, near[r], lim[r], g[r, near[r]:lim[r]].copy()) for r in range(len(g)) if near[r] < lim[r]])
            for r, u, w, _ in band[-1]:
                g[r, u:w] = -np.inf                                         # hidden from the best match only
            G.append(g)
        b1 = _pick(x1, tc, G, k, P)
        for j, g in enumerate(G):
            for r, u, w, v in band[j]:
                g[r, u:w] = v
            for r in np.flatnonzero(b1 >= 0):                               # exclusion zone |s - s1| < e, s = j + r k:
                g[r, max((b1[r] - e - j) // k + 1, 0): max(-((j - b1[r] - e) // k), 0)] = -np.inf   # r from floor((s1 - e - j) / k) + 1
        s1[i], s2[i] = b1, np.where(b1 >= 0, _pick(x1, tc, G, k, P), -1)                       # to below ceil((s1 + e - j) / k)
    return s1[None], s2[None]


def _pick(x1, tc, G, k, P):
    """Start of the exactly best of the phases' float32 bests per window (-1 if no phase has a candidate)."""
    cand = np.full((len(tc), len(G)), -1)
    for j, g in enumerate(G):
        if g.shape[1]:
            r = g.argmax(1)
            cand[:, j] = np.where(np.isfinite(g[np.arange(len(g)), r]), j + r * k, -1)
    D = np.full(cand.shape, np.inf)
    use = cand >= 0
    if use.any():
        r, j = np.nonzero(use)
        D[r, j] = _d(_at(x1, tc[r][None], k, P), _at(x1, cand[r, j][None], k, P))[0]
    b = D.argmin(1)
    return np.where(np.isfinite(D[np.arange(len(D)), b]), cand[np.arange(len(D)), b], -1)


# ---------------------------------------------------------------------------------------------- the evidence
def own(st):
    """Own evidence c from search results (any shape): -log max(d1 / d2, 1e-3), at least 0; 0 without a best or a second match, or if d2 is
    zero up to rounding."""
    ok = (np.asarray(st["s1"]) >= 0) & (np.asarray(st["s2"]) >= 0) & (np.nan_to_num(st["d2"]) > st["tol"])
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(ok, st["d1"] / np.where(ok, st["d2"], 1.0), 1.0)
    return np.where(ok, 0.0 - np.log(np.clip(r, RATIO, 1.0)), 0.0)         # d1 > d2: the stretch just before matched better, no evidence
                                                                            # (0.0 - : +0 there, and the cap exactly -log(1e-3))


def sync(streams, owner, L, starts, stats):
    """Synchronised evidence v (R, q, G). streams[g]: (R, n, C_g) on one clock per row (R runs), or None (missing: v NaN, and no say on the
    others); stats[g]: its search results, arrays (R, q). For every pair of streams of different owners, the exact distance of stream h at
    the best start of stream g. Streams of one shape are stacked and every partner is measured at once."""
    k, P = blocks(L)
    t, owner, G = np.asarray(starts, int), np.asarray(owner), len(streams)
    streams = [None if x is None else np.asarray(x, float) for x in streams]
    R = next(x.shape[0] for x in streams if x is not None)
    tt = np.broadcast_to(t, (R, len(t)))
    z = np.zeros((R, len(t)))
    st = [stats[h] if x is not None else dict(s1=z - 1, s2=z - 1, d2=z, tol=z + 1) for h, x in enumerate(streams)]
    use = np.stack([(np.asarray(s["s2"]) >= 0) & (np.nan_to_num(s["d2"]) > s["tol"]) for s in st], -1)    # (R, q, G): its second match counts
    use &= np.array([x is not None for x in streams])
    d2 = np.stack([np.where(u, s["d2"], 1.0) for s, u in zip(st, np.moveaxis(use, -1, 0))], -1)
    v = np.full((R, len(t), G), np.nan)
    shapes = {x.shape for x in streams if x is not None}
    if len(shapes) == 1:                                                    # a missing stream stands in by another one; `use` masks it
        X = [next(y for y in streams if y is not None) if x is None else x for x in streams]
        if np.prod(next(iter(shapes))) * G * 8 <= 2 ** 24:
            X = np.stack(X, 2)                                              # small: one array (R, n, G, C)
        Bq = _at_all(X, tt, k, P)
    for g, x in enumerate(streams):
        if x is None:
            continue
        s = np.asarray(st[g]["s1"])
        has = s >= 0
        ok = has[..., None] & use & (owner != owner[g])                     # the same sensor's other signal does not count
        if len(shapes) == 1:
            D = np.sqrt(((Bq - _at_all(X, np.where(has, s, 0), k, P)) ** 2).mean((2, 4)))
        else:
            D = np.ones((R, len(t), G))
            for h, y in enumerate(streams):
                if ok[..., h].any():
                    D[..., h] = _d(_at(y, tt, k, P), _at(y, np.where(has, s, 0), k, P))
        with np.errstate(invalid="ignore", divide="ignore"):
            a = np.where(ok, -np.log(np.maximum(D / d2, RATIO)), 0.0)
        v[:, :, g] = np.maximum(0.0, own(st[g]) - np.maximum(a.max(-1), 0.0))
    return v


def _at_all(X, t, k, P):
    """_at for G streams at once, X one array (R, n, G, C) or a list of G arrays (R, n, C): block means (R, q, P, G, C), the same numbers
    either way."""
    i = np.asarray(t)[..., None] + np.arange(P * k)
    r = np.arange(i.shape[0])[:, None, None]
    w = X[r, i] if isinstance(X, np.ndarray) else np.stack([x[r, i] for x in X], -2)
    return w.reshape(*i.shape[:2], P, k, *w.shape[-2:]).mean(3)


def evidence(streams, owner, L, starts, stats=None):
    """Synchronised copy evidence (len(starts), G) of G streams on one clock: each (n,) or (n, C), None = missing (NaN). stats: search results
    at these starts where they are known already (None entries are searched here)."""
    t = np.asarray(starts, int)
    xs = [None if x is None else np.asarray(x, float) for x in streams]
    xs = [None if x is None else x[:, None] if x.ndim == 1 else x for x in xs]
    if all(x is None for x in xs):                                          # no signal at all (an ICU event without data): no copy number
        return np.full((len(t), len(xs)), np.nan)
    st = [None if x is None else stats[g] if stats is not None and stats[g] is not None else search(x, L, t) for g, x in enumerate(xs)]
    return sync([None if x is None else x[None] for x in xs], owner, L, t,
                [None if s is None else {a: np.asarray(s[a])[None] for a in KEYS} for s in st])[0]
