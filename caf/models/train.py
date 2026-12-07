"""Training loops for heads, critic and the reconstruction baseline (plan X3 steps 4-5).

Windows are float32 arrays (n, M, C, L), already normalised with training statistics; avail (n, M) marks
sensors that are present (not erased). Everything here sees CLEAN data only.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from caf.models.nets import Critic, Head, ReconMLP, RegNet


def _dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model_fn, X, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        out.append(model_fn(X[i:i + bs]).float().cpu())
    return torch.cat(out).numpy()


def fit_temperature(logits, y, iters=200):
    """Temperature scaling (Guo et al. 2017) on held-out logits: minimise NLL over T > 0."""
    lg = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=iters)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / logT.exp(), yt)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.detach().exp())


def train_head(Xtr, ytr, Xva, yva, K, seed=0, epochs=30, bs=256, lr=1e-3, smooth=0.05, patience=5):
    """Per-sensor CNN head. X (n, C, L). Early stopping on validation NLL; then temperature scaling on the
    same validation subject. Returns (model, temperature, info)."""
    set_seed(seed)
    dev = _dev()
    Xt = torch.tensor(Xtr, device=dev)
    yt = torch.tensor(ytr, dtype=torch.long, device=dev)
    Xv = torch.tensor(Xva, device=dev)
    model = Head(Xtr.shape[1], K).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            x = Xt[idx]
            x = x * (1 + 0.1 * (torch.rand(len(x), 1, 1, device=dev) - 0.5))      # +-5% gain
            loss = F.cross_entropy(model(x), yt[idx], label_smoothing=smooth)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        lv = predict(model, Xv)
        nll = float(F.cross_entropy(torch.tensor(lv), torch.tensor(yva, dtype=torch.long)))
        if nll < best - 1e-4:
            best, bad = nll, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    lv = predict(model, Xv)
    T = fit_temperature(lv, yva)
    acc = float((lv.argmax(1) == yva).mean())
    return model, T, {"val_nll": best, "val_acc": acc, "epochs": ep + 1, "temperature": T}


def _neg_index(subj, pos, i, min_gap, rng):
    """For each anchor i, a window of the same subject at least min_gap windows away."""
    j = np.empty_like(i)
    for k, a in enumerate(i):
        cand_lo, cand_hi = np.searchsorted(subj, subj[a], "left"), np.searchsorted(subj, subj[a], "right")
        while True:
            b = rng.integers(cand_lo, cand_hi)
            if abs(pos[b] - pos[a]) >= min_gap:
                j[k] = b
                break
    return j


def train_critic(W, avail, subj, pos, min_gap, seed=0, epochs=20, bs=256, lr=1e-3, Wva=None, ava=None,
                 subj_va=None, pos_va=None, widths=None, sensor_shift=0):
    """Binary logistic critic. W (n, M, C, L) clean aligned windows sorted by subject then position;
    subj, pos (n,) subject id and window index. Negatives: channel m from the same subject >= min_gap
    windows away, one per positive, others kept aligned. Augmentation: +-2-sample jitter, +-10% gain,
    and random dropout of the partner sensors (each with prob 0.5, at least one kept) so that single-partner
    scores (critic_pair_logits) are in-distribution."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _dev()
    n, M, C, L = W.shape
    Wt = torch.tensor(W, device=dev)
    At = torch.tensor(avail.astype(np.float32), device=dev)
    model = Critic([C] * M, L=L, **({} if widths is None else {"widths": tuple(widths)})).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    def aug(x):
        shift = int(rng.integers(-2, 3))
        x = torch.roll(x, shift, dims=-1)
        if sensor_shift:                      # X13-R1: each sensor shifted by its own lag (edge-padded, no wrap)
            b_, m_, c_, l_ = x.shape
            s = torch.randint(-sensor_shift, sensor_shift + 1, (b_, m_, 1, 1), device=dev)
            idx = (torch.arange(l_, device=dev).view(1, 1, 1, l_) - s).clamp(0, l_ - 1).expand(b_, m_, c_, l_)
            x = torch.gather(x, -1, idx)
        return x * (1 + 0.2 * (torch.rand(x.shape[0], x.shape[1], 1, 1, device=dev) - 0.5))

    def emb(x):
        return model.embed([x[:, m] for m in range(M)])

    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        for k in range(0, n, bs):
            i = order[k:k + bs]
            j = _neg_index(subj, pos, i, min_gap, rng)
            xi, xj = aug(Wt[i]), aug(Wt[j])
            a = At[i] * At[j]
            if M > 2:                         # drop each sensor as a partner with prob 0.5 (target kept)
                keep = (torch.rand(a.shape, device=dev) < 0.5).float()
                a = a * keep + a * (1 - keep) * (keep.sum(1, keepdim=True) == 0).float()
            Ei, Ej = emb(xi), emb(xj)
            lp = model.score(Ei, Ei, a)
            ln = model.score(Ej, Ei, a)
            wt = At[i] * At[j]
            loss = (F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp), weight=wt)
                    + F.binary_cross_entropy_with_logits(ln, torch.zeros_like(ln), weight=wt))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    info = {}
    if Wva is not None:
        info["val_auroc"] = critic_auroc(model, Wva, ava, subj_va, pos_va, min_gap, seed=seed + 1)
    return model, info


@torch.no_grad()
def critic_logits(model, W, avail, bs=1024):
    """Aligned critic logits (n, M) for windows W (n, M, C, L)."""
    dev = next(model.parameters()).device
    M = W.shape[1]
    out = []
    for i in range(0, len(W), bs):
        x = torch.tensor(W[i:i + bs], device=dev)
        a = torch.tensor(avail[i:i + bs].astype(np.float32), device=dev)
        E = model.embed([x[:, m] for m in range(M)])
        out.append(model.score(E, E, a).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def critic_pair_logits(model, W, avail, bs=1024):
    """Single-partner critic logits L[:, m, j] = T(x^m, x^j) for m != j (diagonal NaN); a pair with a
    missing sensor is NaN. W (n, M, C, L) -> (n, M, M)."""
    dev = next(model.parameters()).device
    n, M = W.shape[:2]
    out = np.full((n, M, M), np.nan, np.float32)
    for i in range(0, n, bs):
        x = torch.tensor(W[i:i + bs], device=dev)
        E = model.embed([x[:, m] for m in range(M)])
        for j in range(M):
            a = torch.zeros(len(x), M, device=dev)
            a[:, j] = 1.0
            lg = model.score(E, E, a).cpu().numpy()          # partner set {j} for every target m
            for m in range(M):
                if m != j:
                    out[i:i + bs, m, j] = lg[:, m]
    out[~(avail[:, :, None] & avail[:, None, :])] = np.nan
    for m in range(M):
        out[:, m, m] = np.nan
    return out


@torch.no_grad()
def critic_auroc(model, W, avail, subj, pos, min_gap, seed=0, n_max=4000):
    """AUROC of aligned vs misaligned (>= min_gap away, same subject) per sensor, averaged."""
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    M = W.shape[1]
    i = rng.choice(len(W), size=min(n_max, len(W)), replace=False)
    i.sort()
    j = _neg_index(subj, pos, i, min_gap, rng)
    xi, xj = torch.tensor(W[i], device=dev), torch.tensor(W[j], device=dev)
    a = torch.tensor((avail[i] & avail[j]).astype(np.float32), device=dev)
    Ei = model.embed([xi[:, m] for m in range(M)])
    Ej = model.embed([xj[:, m] for m in range(M)])
    lp, ln = model.score(Ei, Ei, a).cpu().numpy(), model.score(Ej, Ei, a).cpu().numpy()
    ok = a.cpu().numpy() > 0
    aucs = [roc_auc_score(np.r_[np.ones(ok[:, m].sum()), np.zeros(ok[:, m].sum())],
                          np.r_[lp[ok[:, m], m], ln[ok[:, m], m]]) for m in range(M)]
    return [float(x) for x in aucs]


def _partner_dropout(a, dev):
    """The critic's partner dropout: each sensor kept with prob 0.5; if none is kept, all are kept."""
    keep = (torch.rand(a.shape, device=dev) < 0.5).float()
    return a * keep + a * (1 - keep) * (keep.sum(1, keepdim=True) == 0).float()


def train_regressor(W, avail, seed=0, epochs=20, bs=256, lr=1e-3, hetero=False, chmask=None, beta=0.5):
    """Same-encoder regression of each sensor's window from the others' (plan §U, Stage K). W (n, M, C, L)
    clean windows; avail (n, M); chmask (M, C) bool marks real (not zero-padded) signals. Augmentation: the
    critic's shared +-2-sample roll only (a per-sensor gain would make the target unpredictable). Loss: MSE
    (hetero=False) or beta-NLL (Seitzer et al., ICLR 2022; beta = 0.5) with a log-variance head."""
    set_seed(seed)
    rng = np.random.default_rng(seed)
    dev = _dev()
    n, M, C, L = W.shape
    Wt = torch.tensor(W, device=dev)
    At = torch.tensor(avail.astype(np.float32), device=dev)
    cm = torch.tensor(np.ones((M, C), bool) if chmask is None else chmask, device=dev).float()[..., None]
    model = RegNet([C] * M, L=L, hetero=hetero).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(n)
        for k in range(0, n, bs):
            i = order[k:k + bs]
            x = torch.roll(Wt[i], int(rng.integers(-2, 3)), dims=-1)
            a = At[i]
            a_in = _partner_dropout(a, dev) if M > 2 else a
            mus, lvs = model([x[:, m] for m in range(M)], a_in)
            has_partner = ((a_in.sum(1, keepdim=True) - a_in) > 0).float()
            loss, wsum = 0.0, 0.0
            for m in range(M):
                w = (a[:, m] * has_partner[:, m])[:, None, None] * cm[m][None]       # (B, C, 1)
                r2 = (x[:, m] - mus[m]) ** 2
                if hetero:
                    lv = lvs[m]
                    term = 0.5 * (r2 * torch.exp(-lv) + lv) * torch.exp(lv).detach() ** beta
                else:
                    term = r2
                loss = loss + (term * w).sum()
                wsum = wsum + w.sum() * L
            loss = loss / wsum.clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def reg_residuals(model, W, avail, bs=1024):
    """Yields (slice, mus, lvs, x) per batch with every available partner used (no dropout)."""
    dev = next(model.parameters()).device
    M = W.shape[1]
    for i in range(0, len(W), bs):
        x = torch.tensor(W[i:i + bs], device=dev)
        a = torch.tensor(avail[i:i + bs].astype(np.float32), device=dev)
        mus, lvs = model([x[:, m] for m in range(M)], a)
        yield slice(i, i + len(x)), mus, lvs, x


@torch.no_grad()
def reg_resid_var(model, W, avail, chmask=None):
    """Per-signal residual variance s2 (M, C) on (clean training) windows, for the homoscedastic score."""
    n, M, C, L = W.shape
    num, den = np.zeros((M, C)), np.zeros((M, C))
    for sl, mus, _, x in reg_residuals(model, W, avail):
        ok = (avail[sl].sum(1, keepdims=True) - avail[sl]) > 0
        for m in range(M):
            sel = torch.tensor(avail[sl][:, m] & ok[:, m], device=x.device)
            r2 = ((x[:, m] - mus[m]) ** 2)[sel]
            num[m] += r2.sum((0, 2)).cpu().numpy()
            den[m] += float(sel.sum()) * L
    s2 = num / np.maximum(den, 1.0)
    if chmask is not None:
        s2 = np.where(chmask, s2, 1.0)
    return np.maximum(s2, 1e-6)


@torch.no_grad()
def reg_scores(model, W, avail, chmask=None, s2=None):
    """Per-window, per-sensor anomaly score (n, M), larger = more suspicious; NaN if the target is erased or
    has no available partner. Homoscedastic: mean of r^2 / s2 over real signals and samples (Kullaa-style).
    Heteroscedastic: mean Gaussian NLL 0.5 (r^2 / sigma^2 + log sigma^2)."""
    n, M, C, L = W.shape
    cmask = np.ones((M, C), bool) if chmask is None else chmask
    out = np.full((n, M), np.nan)
    for sl, mus, lvs, x in reg_residuals(model, W, avail):
        for m in range(M):
            cs = torch.tensor(np.flatnonzero(cmask[m]), device=x.device)
            r2 = ((x[:, m] - mus[m]) ** 2)[:, cs]
            if lvs is not None:
                lv = lvs[m][:, cs]
                v = 0.5 * (r2 * torch.exp(-lv) + lv)
            else:
                v = r2 / torch.tensor(s2[m][cmask[m]], device=x.device, dtype=r2.dtype)[None, :, None]
            out[sl, m] = v.mean((1, 2)).cpu().numpy()
    ok = avail & ((avail.sum(1, keepdims=True) - avail) > 0)
    out[~ok] = np.nan
    return out


def window_features(W):
    """Hand-crafted per-sensor features for the reconstruction baseline: per signal mean, SD, mean |diff|,
    range. W (n, M, C, L) -> (n, M, 4C)."""
    d = np.abs(np.diff(W, axis=-1)).mean(-1)
    return np.concatenate([W.mean(-1), W.std(-1), d, W.max(-1) - W.min(-1)], -1).astype(np.float32)


def train_recon(Ftr, seed=0, epochs=40, bs=256, lr=1e-3):
    """Cross-modal reconstruction MLP on clean features (n, M, nf), standardised inside."""
    set_seed(seed)
    dev = _dev()
    mu, sd = Ftr.reshape(-1, Ftr.shape[-1]).mean(0), Ftr.reshape(-1, Ftr.shape[-1]).std(0) + 1e-6
    Ft = torch.tensor((Ftr - mu) / sd, device=dev)
    model = ReconMLP(Ftr.shape[-1], Ftr.shape[1]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    for ep in range(epochs):
        perm = torch.randperm(len(Ft), device=dev)
        for i in range(0, len(Ft), bs):
            x = Ft[perm[i:i + bs]]
            loss = F.mse_loss(model(x), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model, (mu, sd)


@torch.no_grad()
def recon_residual(model, norm, Fx):
    """Mean squared standardised reconstruction error per sensor (n, M)."""
    mu, sd = norm
    dev = next(model.parameters()).device
    x = torch.tensor((Fx - mu) / sd, device=dev, dtype=torch.float32)
    out = []
    for i in range(0, len(x), 4096):
        xb = x[i:i + 4096]
        out.append(((model(xb) - xb) ** 2).mean(-1).cpu())
    return torch.cat(out).numpy()
