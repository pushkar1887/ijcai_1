"""VOUCH, steps 2 to 6 (plan 5 and 6). Step 1 (relations) comes from a field object, see caf/fields/.

A field object offers
    kinds                         names of its relation groups, e.g. ("between", "inside")
    M                             number of sensors
    onesided                      kinds whose errors only count when positive
    floor                         {kind: smallest scale}
    may                           {kind: (M,) bool}  sensors this kind may blame (boundary rule)
    fit(worlds) -> model          symmetric in the worlds
    errors(model, batch)          {kind: (N, T, P)}  raw relation errors, NaN = not available
    patterns(model)               {kind: (M, P, r)}  columns: what sensor m alone can do to the raw errors
    data[w]                       batch of the healthy runs of training world w
    refit                         False if errors do not depend on the worlds (ICU: every patient is its own reference)
and, only for Options.context (R4-B, plan 5.13),
    activity(batch) -> (N, T, A)  float signals of how calm or disturbed each window is, NaN where unknown; each belongs to one sensor, so a
                                  broken sensor moves only its own (wearables: motion energies; plant: hourly log spreads; ICU: amplitudes)
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field as _f
from itertools import combinations

import numpy as np

from caf.vouch import limit  # noqa: F401  (the two-layer limit of T1)

G_MIN = 0.1                                                                 # smallest channel scale: a channel silent in all worlds must not explode


@dataclass(frozen=True)
class Options:
    windows: tuple = (1,)                                                   # window lengths in base windows
    smax: int = 1                                                           # largest set of broken sensors
    wait: int = 2                                                           # the score must hold for this many more windows
    gate: bool = True
    clear: float = 0.0                                                      # > 0: the gate also opens if the best set leaves at most this share of what the next best leaves
    recheck: bool = False                                                   # a set taken only because it was clearly best, with a leftover above tau: try bigger sets too
    contrast: bool = True
    kinds: tuple | None = None                                              # None = all kinds of the field
    boundary: bool = True
    q: float = 0.95                                                         # quantile over worlds for scales, gate and channel scales
    # VOUCH-2 (round 2, 2026-12-23). The defaults keep the frozen method of freeze-1 exactly.
    shape: str = "world"                                                    # "window": scales, gate, channel scales and prices from all healthy
    qw: float = 0.99                                                        #   windows of the left-out worlds pooled (every world the same weight), at qw
    combine: str = "max"                                                    # "fisher": parts add their evidence -log(tail) instead of the largest one
    price: bool = False                                                     # a set of two or more must leave clearly less than the best single sensor
    # Round 3 (2026-12-24, plan 5.11). Defaults keep VOUCH-1 and VOUCH-2 exactly.
    #   combine "kind": the largest evidence over the window lengths of one kind, added over kinds (the same relation at lengths 1, 4, 8 is
    #   nearly the same evidence three times); "hmp": -log of the harmonic mean of the parts' tail shares (Wilson 2019), valid under dependence.
    reliab: bool = False                                                    # weight each part by how well its healthy tail carries over to a left-out world
    cusum: bool = False                                                     # evidence builds up over time (Page 1954) instead of having to hold for `wait`
    # Round 4 (2026-12-25, plan 5.13). 0 keeps VOUCH-1 and VOUCH-2 exactly.
    context: int = 0                                                        # R4-B: number of context categories with their own scale (round 4: 5)
    # Round 5 (2026-12-29, plan 5.14). () keeps VOUCH-1 to VOUCH-3 exactly.
    branch: tuple = ()                                                      # R5C: kinds that add their evidence apart; the larger of the two sums counts
    # E5 (2026-12-30, plan 10): a part removed. False keeps VOUCH-1 to VOUCH-3 exactly.
    insample: bool = False                                                  # scales, gate, part scales and tails from each world's errors under the
                                                                            #   fit that saw it (normal running), not the fit without it; the limit stays

    def __post_init__(self):
        if self.context and self.shape != "window":
            raise ValueError("Options.context needs shape='window': the factors are window quantiles over the pooled ones")


# ---------------------------------------------------------------------------------------------- step 3
def basis(S):
    """(n, P, r) pattern columns -> (P, n*r) orthonormal columns per set; directions that do not exist become zero columns."""
    u, d, _ = np.linalg.svd(S, full_matrices=False)
    keep = d > 1e-9 * np.maximum(d.max(-1, keepdims=True), 1e-300)
    u = u * keep[:, None, :]
    return np.moveaxis(u, 0, 1).reshape(S.shape[1], -1)


def leftovers(q, U, n):
    """(W, n): distance from every row of q (W, P) to every set's span."""
    p = q @ U
    return np.sqrt(np.maximum((q ** 2).sum(1)[:, None] - (p ** 2).reshape(len(q), n, -1).sum(-1), 0.0))


def best_set(q, U, n):
    """Index of the set with the smallest leftover, that leftover, and the next one."""
    out = np.zeros(len(q), int), np.zeros(len(q)), np.zeros(len(q))
    for a in range(0, len(q), 4096):
        e = leftovers(q[a:a + 4096], U, n)
        i = e.argmin(1)
        out[0][a:a + 4096], out[1][a:a + 4096] = i, e[np.arange(len(e)), i]
        e[np.arange(len(e)), i] = np.inf
        out[2][a:a + 4096] = e.min(1) if n > 1 else np.sqrt((q[a:a + 4096] ** 2).sum(1))
    return out


@dataclass
class Part:
    """One channel: a kind of relation at one window length, with everything learned from a set of worlds."""
    kind: str
    n: int
    s: np.ndarray
    may: np.ndarray
    sets: list                                                              # [(members (n_sets, size), U)], smallest sets first
    tau: float = np.inf
    g: float = 1.0
    drop: float = 0.0                                                       # price of a bigger set (opt.price)
    cal: list | None = None                                                 # healthy tail per sensor (every combine but "max")
    w: float = 1.0                                                          # reliability weight (opt.reliab)
    k: float = 0.0                                                          # allowance of the running sum (opt.cusum); the same on every part
    edges: np.ndarray | None = None                                         # context categories (opt.context): cuts of the healthy contexts
    f: np.ndarray | None = None                                             #   and the factor of every category

    def factor(self, c):
        """Factor per row from the rows' contexts c (rows,) (opt.context): that of the row's category, 1 for a row without a context."""
        return np.where(np.isfinite(c), self.f[np.searchsorted(self.edges, c, side="right")], 1.0)

    def evidence(self, b):
        """-log of the share of healthy windows (every world the same weight) whose raw score reaches b, per sensor; exponential beyond the
        healthy 95% point (peaks over a threshold, Balkema & de Haan 1974), so a fault far outside the healthy range keeps growing."""
        out = np.zeros(b.shape)
        for m, (v, tail, u, pex, beta) in enumerate(self.cal):
            x = b[:, m]
            emp = tail[np.minimum(np.searchsorted(v, x, side="left"), len(v) - 1)]
            far = -np.log(pex) + np.maximum(x - u, 0.0) / beta              # in logs: exp() would underflow to 0 and give infinite evidence
            out[:, m] = np.where(x <= 0, 0.0, np.where(x > u, far, -np.log(np.maximum(emp, pex))))
        return out

    def raw(self, q, opt):
        """(W, M) score per sensor for scaled errors q (W, P): only the set that explains best can score.
        With opt.recheck, a window whose set was taken only for being clearly best, while it still leaves more than a healthy world (tau),
        also tries the bigger sets; a bigger set that leaves no more than tau adds its members (a strong fault must not hide a second one)."""
        B, M = np.zeros((len(q), len(self.may))), len(self.may)
        todo, again, left = np.arange(len(q)), np.zeros(0, int), None
        for mem, U in self.sets:
            rows = np.r_[todo, again]
            if not len(rows):
                break
            i, e, nxt = best_set(q[rows], U, len(mem))
            if left is None:
                left = e.copy()                                             # leftover of the best single sensor
            b = (nxt - e) / (1 + e) if opt.contrast else nxt / (1 + e)
            tight = e <= self.tau if opt.gate else np.ones(len(e), bool)
            good = tight | (e <= opt.clear * nxt) if opt.gate else tight
            if opt.price and mem.shape[1] > 1:                              # a second sensor must earn its place
                paid = left[rows] - e >= self.drop
                tight, good = tight & paid, good & paid
            new = np.arange(len(rows)) < len(todo)                          # windows nobody has been named in yet
            take = np.where(new, good, tight)
            r, c = np.repeat(rows[take], mem.shape[1]), mem[i[take]].ravel()
            B[r, c] = np.maximum(B[r, c], np.repeat(b[take], mem.shape[1]))
            todo = rows[new & ~good]
            again = rows[~tight & (good | ~new)] if opt.recheck else again[:0]
        assert B.shape[1] == M
        return np.where(self.may, np.maximum(B, 0.0), 0.0), left


def smooth(r, n):
    """Mean of the last n windows (N, T, P); NaN until n windows exist or if one of them is missing."""
    if n == 1:
        return r
    out = np.full_like(r, np.nan)
    if r.shape[1] >= n:
        out[:, n - 1:] = np.lib.stride_tricks.sliding_window_view(r, n, axis=1).mean(-1)
    return out


def prepare(r, n, onesided):
    r = smooth(r, n)
    return np.maximum(r, 0.0) if onesided else r


def hold(S, w):
    """Score that held for the last w extra windows, per sensor. S (N, T, M)."""
    if w == 0:
        return S
    out = np.zeros_like(S)
    if S.shape[1] > w:
        out[:, w:] = np.lib.stride_tricks.sliding_window_view(S, w + 1, axis=1).min(-1)
    return out


# ---------------------------------------------------------------------------------------------- steps 2 and 3, learned from worlds
def channels(fd, opt):
    return [(k, n) for k in (opt.kinds or fd.kinds) for n in opt.windows]


def pooled_quantile(vals, q):
    """Quantile of the healthy windows of all worlds pooled, every world with the same total weight. vals: one 1-D array per world."""
    v = [x[np.isfinite(x)] for x in (np.asarray(a, float).ravel() for a in vals)]
    v = [x for x in v if len(x)]
    if not v:
        return np.nan
    x, w = np.concatenate(v), np.concatenate([np.full(len(a), 1 / len(a)) for a in v])
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    return float(x[o][min(np.searchsorted(c, q), len(x) - 1)])


def healthy_tail(vals, u_q=0.95):
    """Tail of the healthy raw scores of one sensor (one array per world, every world the same weight): sorted values, share of healthy
    windows at or above each, threshold u, share above u, mean excess above u."""
    v = [np.asarray(a, float).ravel() for a in vals if len(a)]
    if not v:
        return np.array([0.0]), np.array([1.0]), 0.0, 1.0, G_MIN
    x, w = np.concatenate(v), np.concatenate([np.full(len(a), 1 / len(a)) for a in v])
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o] / w.sum()
    tail = np.cumsum(w[::-1])[::-1]
    u = pooled_quantile(v, u_q)
    above = x > u
    pex = max(float(w[above].sum()), 1 / (len(x) + 1))
    beta = float(np.average(x[above] - u, weights=w[above])) if above.any() else G_MIN
    return x, tail, u, pex, max(beta, 1e-6)


# ---------------------------------------------------------------------------------------------- R4-B: scales by context (plan 5.13)
def activity_norm(fd, W):
    """Median and MAD (floor 1e-6) of every activity signal over the healthy windows of the worlds W, every world the same weight."""
    if not hasattr(fd, "activity"):
        raise TypeError(f"{type(fd).__name__} offers no activity(batch), which Options.context needs")
    A = [np.asarray(fd.activity(fd.data[w]), float) for w in W]
    A = [a.reshape(-1, a.shape[-1]) for a in A]
    med = np.array([pooled_quantile([a[:, i] for a in A], 0.5) for i in range(A[0].shape[1])])
    mad = np.array([pooled_quantile([np.abs(a[:, i] - m) for a in A], 0.5) for i, m in enumerate(med)])
    return med, np.maximum(mad, 1e-6)                                       # a signal that no window shows stays NaN and has no say


def context(fd, norm, batch):
    """(N, T) context of every window: the median over the activity signals of each one standardised by the fit's median and MAD. One broken
    sensor moves only its own signals, so the median stays between healthy values. NaN where no signal is known."""
    med, mad = norm
    z = (np.asarray(fd.activity(batch), float) - med) / mad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # all-NaN window: NaN
        return np.nanmedian(z, -1)


def context_scales(X, s, ok, Cn, opt, floor, common):
    """Categories and factors of one part. X: its errors per world, s its scales, ok its windows, Cn their contexts (rows,). The cuts are the
    i / opt.context points of the healthy windows' contexts, every world the same weight. Factor of a category = the median over relations
    of (qw-quantile of |error| in the category + floor) / s, same weights; a common kind uses the length of the error vector. 1 for a
    category that fewer than two worlds reach, or without finite errors. Returns (edges, factors)."""
    K = opt.context
    use = [o & np.isfinite(c) for o, c in zip(ok, Cn)]
    edges = np.array([pooled_quantile([c[u] for c, u in zip(Cn, use)], b / K) for b in range(1, K)])
    cat = [np.where(u, np.searchsorted(edges, c, side="right"), -1) for c, u in zip(Cn, use)]
    f, rel = np.ones(K), np.flatnonzero(np.isfinite(s))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)                     # nothing finite in a category: NaN, then factor 1
        for b in range(K):
            if sum((c == b).any() for c in cat) < 2:
                continue
            if common:
                r = (pooled_quantile([np.sqrt((x ** 2).sum(-1)).ravel()[(c == b) & np.isfinite(x).all(-1).ravel()] for x, c in zip(X, cat)], opt.qw) + 1e-9) / s[0]
            else:
                a = [np.abs(x).reshape(-1, x.shape[-1])[c == b] for x, c in zip(X, cat)]
                r = np.nanmedian([(pooled_quantile([v[:, j] for v in a], opt.qw) + floor) / s[j] for j in rel]) if len(rel) else np.nan
            f[b] = r if np.isfinite(r) else 1.0
    return edges, f


def learn(fd, model, E, opt, C=None):
    """Scales, gate and channel scales from E = [{kind: errors of one world under a fit that never saw it}]. Symmetric in the worlds.
    opt.shape "world": each from the worst window of each world, then the q-quantile over worlds (frozen method). "window": from all healthy
    windows pooled at qw, every world the same weight, so one person's worst window no longer sets the shape of the score (round 2).
    opt.context (round 4, R4-B): C = [(N, T) context of every world of E, same order]; each part divides its scaled errors by the factor of
    the window's context category (context_scales), and gate, channel scale and healthy tails are learned from these."""
    S, parts, RR, OK = fd.patterns(model), [], [], []
    win = opt.shape == "window"
    if opt.context and (C is None or len(C) != len(E)):
        raise ValueError("Options.context needs the context of every world of E, in the same order (C)")
    for kind, n in channels(fd, opt):
        X = [prepare(e[kind], n, kind in fd.onesided) for e in E]
        ok = [np.isfinite(x).any(-1).ravel() for x in X]                    # windows that exist
        with np.errstate(all="ignore"):
            pk = np.array([np.nanmax(np.where(np.isfinite(x), np.abs(x), -np.inf), (0, 1)) for x in X])
        pk = np.where(np.isfinite(pk), pk, np.nan)
        seen = np.isfinite(pk).sum(0) >= max(2, len(X) // 4)                # a relation hardly any world can show has no say
        if win:
            s = np.array([pooled_quantile([np.abs(x[..., j]) for x in X], opt.qw) if seen[j] else np.inf for j in range(len(seen))])
            s = np.where(np.isfinite(s), s, np.inf) + fd.floor.get(kind, 1e-9)
        else:
            s = np.where(seen, np.nanquantile(np.where(seen, pk, 0.0), opt.q, axis=0), np.inf) + fd.floor.get(kind, 1e-9)
        if kind in getattr(fd, "common", ()):                               # one scale: the length of the whole error vector
            with np.errstate(all="ignore"):
                if win:
                    s = np.full(len(s), pooled_quantile([np.sqrt((x ** 2).sum(-1))[np.isfinite(x).all(-1)] for x in X], opt.qw) + 1e-9)
                else:                                                       # in the worst window
                    v = [np.nanmax(np.sqrt((x ** 2).sum(-1))) if np.isfinite(x).all(-1).any() else 0.0 for x in X]
                    s = np.full(len(s), float(np.quantile(v, opt.q)) + 1e-9)
        pat = np.where(np.isfinite(s)[None, :, None], S[kind] / s[None, :, None], 0.0)
        sets = []
        for size in range(1, opt.smax + 1):
            mem = np.array(list(combinations(range(fd.M), size)))
            sets.append((mem, basis(np.concatenate([pat[mem[:, i]] for i in range(size)], -1))))
        may = fd.may.get(kind, np.ones(fd.M, bool)) if opt.boundary else np.ones(fd.M, bool)
        p = Part(kind, n, s, may, sets)
        Z = [scaled(x, s) for x in X]
        if opt.context:                                                     # one factor per row: the sizes move, the spans of the sets do not
            Cn = [smooth(c[..., None], n)[..., 0].ravel() for c in C]       # length n: the mean context of the same windows
            p.edges, p.f = context_scales(X, s, ok, Cn, opt, fd.floor.get(kind, 1e-9), kind in getattr(fd, "common", ()))
            Z = [z / p.factor(c)[:, None] for z, c in zip(Z, Cn)]
        if opt.gate:
            e1 = [best_set(z, sets[0][1], fd.M)[1] for z in Z]
            p.tau = pooled_quantile([e[o] for e, o in zip(e1, ok)], opt.qw) if win else float(np.quantile([e.max() for e in e1], opt.q))
            if opt.price and len(sets) > 1:                                 # how much a pair leaves less than a single sensor, in healthy windows
                d = [(e - best_set(z, sets[1][1], len(sets[1][0]))[1])[o] for e, z, o in zip(e1, Z, ok)]
                p.drop = max(pooled_quantile(d, opt.qw), 0.0)
        R = [p.raw(z, opt)[0] for z in Z]
        if win:
            p.g = max(pooled_quantile([r.max(1)[o] for r, o in zip(R, ok)], opt.qw), G_MIN)
        else:
            p.g = max(float(np.quantile([r.max() for r in R], opt.q)), G_MIN)
        if opt.combine != "max":
            p.cal = [healthy_tail([r[o, m] for r, o in zip(R, ok)]) for m in range(fd.M)]
        if opt.reliab:
            p.w = reliability([r.max(1)[o] for r, o in zip(R, ok)])
        parts.append(p)
        RR.append(R), OK.append(ok)
    if opt.cusum and parts:                                                 # allowance: what the most suspect sensor of a healthy window reaches
        C = [combine(parts, [R[i] for R in RR], opt).max(1) for i in range(len(E))]
        use = [np.any([o[i] for o in OK], 0) for i in range(len(E))]
        k = pooled_quantile([c[u] for c, u in zip(C, use)], 0.95)
        for p in parts:
            p.k = 0.0 if not np.isfinite(k) else float(k)
    return parts


def reliability(b, q=0.95):
    """Weight of a part from its healthy raw scores b (one array per world, scored under fits that never saw that world). For each world, the
    share of its windows above the q-quantile of the other worlds pooled; a part whose tail carries over has about 1 - q in every world, up to
    sampling (binomial, two SDs for that world's number of windows). Excess = what is left above that; weight = (1 - q) / ((1 - q) + the 90%
    quantile of the excess over worlds): 1 when the tail carries over, small when some worlds are far off."""
    b = [x for x in b if len(x)]
    if len(b) < 3:
        return 1.0
    a = 1 - q
    ex = [max(0.0, float(np.mean(b[i] > pooled_quantile(b[:i] + b[i + 1:], q))) - a - 2 * np.sqrt(a * q / len(b[i]))) for i in range(len(b))]
    return float(a / (a + np.quantile(ex, 0.9)))


def combine(parts, raws, opt):
    """Score per sensor (rows, M) from the raw scores (rows, M) of every part, before the wait."""
    if opt.combine == "max":
        return np.max([r / p.g for p, r in zip(parts, raws)], 0)
    ev = [p.evidence(r) for p, r in zip(parts, raws)]
    if opt.combine == "fisher" and opt.branch:                              # R5C (plan 5.14): the branch kinds add up apart from the rest,
        a = [e if p.w == 1.0 else p.w * e for p, e in zip(parts, ev) if p.kind not in opt.branch]      # and the larger sum counts, so a
        b = [e if p.w == 1.0 else p.w * e for p, e in zip(parts, ev) if p.kind in opt.branch]          # branch's healthy evidence no
        return np.maximum(np.sum(a, 0) if a else 0.0, np.sum(b, 0) if b else 0.0)                     # longer adds to every sensor's sum
    if opt.combine == "fisher":                                             # evidence adds up over the parts (Fisher 1932); added in part
        out = ev[0] * parts[0].w if parts[0].w != 1.0 else ev[0]            # order, as in VOUCH-2, so its scores stay bit for bit the same
        for p, e in zip(parts[1:], ev[1:]):
            out = out + (e if p.w == 1.0 else p.w * e)
        return out
    if opt.combine == "kind":                                               # largest over the window lengths of a kind, added over kinds
        kinds = list(dict.fromkeys(p.kind for p in parts))
        return np.sum([np.max([p.w * e for p, e in zip(parts, ev) if p.kind == k], 0) for k in kinds], 0)
    if opt.combine == "hmp":                                                # -log of the weighted harmonic mean of exp(-evidence)
        w = np.array([p.w for p in parts], float)
        return np.logaddexp.reduce(np.stack(ev) + np.log(w / w.sum())[:, None, None], axis=0)
    raise ValueError(opt.combine)


def cusum(B, k):
    """Running sum over windows (N, T, M), reset at zero: S_t = max(0, S_(t-1) + B_t - k) (Page 1954)."""
    out, S = np.empty_like(B), np.zeros((B.shape[0], B.shape[2]))
    for t in range(B.shape[1]):
        S = np.maximum(0.0, S + B[:, t] - k)
        out[:, t] = S
    return out


def scaled(x, s):
    return np.nan_to_num(x / s, nan=0.0, posinf=0.0, neginf=0.0).reshape(-1, x.shape[-1])


@dataclass
class Fit:
    fd: object
    model: object
    parts: list
    opt: Options
    norm: tuple | None = None                                               # median and MAD of the activity signals of the fit's worlds (opt.context)

    def score(self, batch, detail=False):
        """(N, T, M) score per sensor; detail: also the largest scaled error (N, T), for "can't tell"."""
        R, raws, big, shape = self.fd.errors(self.model, batch), [], None, None
        if self.opt.context:
            ctx = context(self.fd, self.norm, batch)
        for p in self.parts:
            x = prepare(R[p.kind], p.n, p.kind in self.fd.onesided)
            z = scaled(x, p.s)
            if self.opt.context:
                z = z / p.factor(smooth(ctx[..., None], p.n)[..., 0].ravel())[:, None]
            raws.append(p.raw(z, self.opt)[0])
            shape = x.shape[:2]
            if detail:
                m = np.abs(z).max(1).reshape(x.shape[:2])
                big = m if big is None else np.maximum(big, m)
        B = combine(self.parts, raws, self.opt).reshape(*shape, -1)
        B = cusum(B, self.parts[0].k) if self.opt.cusum else hold(B, self.opt.wait)
        return (B, big) if detail else B


class Vouch:
    """The method for one set of training worlds. use='all': every left-out fit must agree (exact promise); 'one': one fit on all worlds."""

    def __init__(self, fd, worlds, opt=Options(), split=False):
        self.fd, self.worlds, self.opt, self.split = fd, list(worlds), opt, split
        W = self.worlds
        if split:                                                           # first half learns, second half sets the limit
            a, b = W[: len(W) // 2], W[len(W) // 2:]
            self.one = self._fit(a)
            self.fits, self.peaks = [self.one], [self._peak(self.one, w) for w in b]
            return
        self._pair = {}
        self.fits = [self._fit([w for w in W if w != k]) for k in W]
        self.one = self._fit(W)
        self.peaks = [self._peak(f, k) for f, k in zip(self.fits, W)]
        del self._pair

    def _fit(self, W):
        fd, model, E = self.fd, self.fd.fit(W), []
        for w in W:                                                         # errors of w under the fit without w
            if not fd.refit or self.opt.insample:                           # E5: under the fit that saw w
                E.append(fd.errors(model, fd.data[w]))
                continue
            key = frozenset(x for x in W if x != w)
            if key not in self._pair:
                self._pair[key] = fd.fit(sorted(key))
            E.append(fd.errors(self._pair[key], fd.data[w]))
        if self.opt.context:                                                # contexts of the fit's own worlds, scaled by them, same order as E
            norm = activity_norm(fd, W)
            return Fit(fd, model, learn(fd, model, E, self.opt, [context(fd, norm, fd.data[w]) for w in W]), self.opt, norm)
        return Fit(fd, model, learn(fd, model, E, self.opt), self.opt)

    def _peak(self, fit, w):
        return fit.score(self.fd.data[w]).max((1, 2))

    def limit(self, alpha):
        return limit(self.peaks, alpha)

    def score(self, batch, use="all"):
        """'one': one fit on all worlds. 'all': smallest score of the left-out fits. 'plus': minus the share of left-out worlds (plus one)
        whose peak is at least the score under their own left-out fit; compare with -alpha (jackknife+, proved at 2 alpha)."""
        return self.scores(batch, (use,))[use]

    def scores(self, batch, uses=("one", "all", "plus")):
        out = {}
        if "one" in uses or self.split:
            out["one"] = self.one.score(batch)
        if self.split:
            return {u: out["one"] for u in uses}
        if set(uses) & {"all", "plus"}:
            S = n = None
            for f, v in zip(self.fits, self.peaks):
                x = f.score(batch)
                S = x if S is None else np.minimum(S, x)
                m = 1 - np.searchsorted(np.sort(v), x, side="left") / len(v)
                n = m if n is None else n + m
            out["all"], out["plus"] = S, -(1 + n) / (len(self.fits) + 1)
        return {u: out[u] for u in uses}

    def cut(self, alpha, use="all"):
        """The value a score must exceed for a blame."""
        return -alpha - 1e-9 if use == "plus" else self.limit(alpha)


# ---------------------------------------------------------------------------------------------- step 5
def first_blame(S, c, start, horizon):
    """First window in [start, start + horizon) where some sensor passes c. Returns (time or -1, (N, M) named sensors at that time)."""
    over = S > c
    t = np.arange(S.shape[1])[None]
    ok = over.any(-1) & (t >= start[:, None]) & (t < (start + horizon)[:, None])
    i = np.where(ok.any(1), ok.argmax(1), -1)
    return i, over[np.arange(len(S)), i] & (i >= 0)[:, None]


# ---------------------------------------------------------------------------------------------- step 6
def trust(B, c, kappa=1.0, down=0.8, up=0.05):
    """Trust per sensor over time (N, T, M) from scores B and limit c: full below c, falls fast, returns slowly."""
    u = np.clip(1 - (B / c - 1) / kappa, 0, 1) if np.isfinite(c) else np.ones_like(B)
    r, out = np.ones((B.shape[0], B.shape[2])), np.empty(B.shape)
    for t in range(B.shape[1]):
        d = u[:, t] - r
        r = r + np.where(d < 0, down, up) * d
        out[:, t] = r
    return out


def trust_lost(B, c, **kw):
    """Loss of T4 for the healthy runs of one world: mean over runs of the worst sensor's mean trust lost."""
    return float((1 - trust(B, c, **kw)).mean(1).max(1).mean())


def trust_limit(worlds, alpha, grid=None, **kw):
    """Smallest c on a grid with (sum of losses + 1) / (K + 1) <= alpha. worlds = healthy scores per left-out world."""
    grid = np.geomspace(0.05, 1e3, 120) if grid is None else grid
    lo, hi = 0, len(grid)                                                   # the loss falls with c (T4a): bisection
    while lo < hi:
        m = (lo + hi) // 2
        if (sum(trust_lost(B, grid[m], **kw) for B in worlds) + 1) / (len(worlds) + 1) <= alpha + 1e-12:
            hi = m
        else:
            lo = m + 1
    return float(grid[lo]) if lo < len(grid) else np.inf
