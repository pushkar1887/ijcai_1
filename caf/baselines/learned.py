"""B5 to B7: learned baselines, written in PyTorch from the papers and the public code (commits in plan 8.1). Same interface as classic.py.

Raw input: batch["raw"] (N, samples, C), already in healthy SDs; fd.spw samples per base window, fd.skip windows to drop at the start,
fd.raw_owner says which sensor a signal belongs to. Every training world has the same weight in every mini-batch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def raws(fd, worlds):
    return [torch.tensor(np.nan_to_num(fd.data[w]["raw"]), dtype=torch.float32, device=DEV) for w in worlds]


def lengths(fd, worlds):
    """Usable samples per run of every world (a plant run ends at its trip; elsewhere the whole run)."""
    return [np.minimum(fd.data[w].get("raw_n", np.full(len(fd.data[w]["raw"]), fd.data[w]["raw"].shape[1])), fd.data[w]["raw"].shape[1]) for w in worlds]


def usable(n, S):
    """(N, S) bool: samples before the end of each run."""
    return np.arange(S)[None] < np.asarray(n)[:, None]


def sample(R, L, n, g, ns):
    """n windows of L samples inside the usable part of the runs, equally often from every world: (n, L, C)."""
    k = torch.randint(len(R), (n,), generator=g, device=DEV)
    out = []
    for i, r in enumerate(R):
        m = int((k == i).sum())
        if m:
            room = torch.tensor(ns[i] - L + 1, device=DEV).clamp(min=0)
            a = torch.multinomial(room.float(), m, replacement=True, generator=g)
            t = (torch.rand(m, generator=g, device=DEV) * room[a]).long()
            out.append(r[a[:, None], t[:, None] + torch.arange(L, device=DEV)])
    return torch.cat(out)


def to_windows(fd, e):
    """Per-sample, per-signal scores (N, S, C) -> mean per base window -> largest signal of every sensor (N, T, M)."""
    N, S, C = e.shape
    w = e[:, : S // fd.spw * fd.spw].reshape(N, -1, fd.spw, C).mean(2)[:, fd.skip:]
    return np.stack([w[..., fd.raw_owner == m].max(-1) for m in range(fd.M)], -1)


def moving(e, n):
    c = np.cumsum(np.concatenate([np.zeros((len(e), 1, e.shape[2])), e], 1), 1)
    i = np.arange(1, e.shape[1] + 1)
    j = np.maximum(i - n, 0)
    return (c[:, i] - c[:, j]) / (i - j)[None, :, None]


# ------------------------------------------------------------------------------------------------ B5
class PerChannel(nn.Module):
    """One dense autoencoder 30-16-5-16-30 with tanh per signal, all trained at once (AutoEncoderModule of mvts-ano-eval)."""

    def __init__(self, C, L=30, h=5):
        super().__init__()
        d = [L, 16, h, 16, L]
        self.w = nn.ParameterList([nn.Parameter(torch.empty(C, a, b)) for a, b in zip(d[:-1], d[1:])])
        self.b = nn.ParameterList([nn.Parameter(torch.empty(C, 1, b)) for b in d[1:]])
        for w, b in zip(self.w, self.b):
            nn.init.uniform_(w, -1 / w.shape[1] ** .5, 1 / w.shape[1] ** .5)            # the default of nn.Linear
            nn.init.uniform_(b, -1 / w.shape[1] ** .5, 1 / w.shape[1] ** .5)

    def forward(self, x):                                                   # x (C, B, L)
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i in (0, 2):                                                 # the repository puts no tanh after the code and the output
                x = torch.tanh(x)
        return x


class UnivarAE:
    """B5 (Garg et al. 2021): autoencoder per signal, error of the window's last sample, Gaussian score of its 10-sample mean."""
    name, L = "B5 autoencoder per sensor", 30

    def __init__(self, seed=0, steps=2500):
        self.seed, self.steps = seed, steps

    def fit(self, fd, worlds):
        torch.manual_seed(self.seed)
        g, R, ns = torch.Generator(DEV).manual_seed(self.seed), raws(fd, worlds), lengths(fd, worlds)
        net = PerChannel(R[0].shape[2]).to(DEV)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(self.steps):
            x = sample(R, self.L, 512, g, ns).permute(2, 0, 1)
            loss = ((net(x) - x) ** 2).mean((1, 2)).sum()
            opt.zero_grad(), loss.backward(), opt.step()
        net.eval()
        S = [moving(self._err(net, r), 10)[usable(n, r.shape[1])] for r, n in zip(R, ns)]
        mu = np.mean([s.mean(0) for s in S], 0)
        sd = np.sqrt(np.mean([((s - mu) ** 2).mean(0) for s in S], 0)) + 1e-9
        return net, mu, sd

    def _err(self, net, r):
        with torch.no_grad():
            x = F.pad(r.permute(2, 0, 1), (self.L - 1, 0), mode="replicate").unfold(2, self.L, 1)          # (C, N, S, L)
            C, N, S, L = x.shape
            out = [((net(x[:, i:i + 16].reshape(C, -1, L)) - x[:, i:i + 16].reshape(C, -1, L))[..., -1] ** 2).reshape(C, -1, S) for i in range(0, N, 16)]
            return torch.cat(out, 1).permute(1, 2, 0).cpu().numpy().astype(float)

    def score(self, fd, m, b):
        r = torch.tensor(np.nan_to_num(b["raw"]), dtype=torch.float32, device=DEV)
        return to_windows(fd, np.maximum((moving(self._err(m[0], r), 10) - m[1]) / m[2], 0))


# ------------------------------------------------------------------------------------------------ B6
class GDNnet(nn.Module):
    """GDN without torch-geometric: attention over each node's top-k most similar nodes plus itself (models/GDN.py, graph_layer.py)."""

    def __init__(self, N, w=5, d=64, k=15):
        super().__init__()
        self.emb = nn.Embedding(N, d)
        nn.init.kaiming_uniform_(self.emb.weight, a=5 ** .5)
        self.lin = nn.Linear(w, d, bias=False)
        self.ai, self.aj = nn.Parameter(torch.empty(1, d)), nn.Parameter(torch.empty(1, d))
        for p in (self.lin.weight, self.ai, self.aj):
            nn.init.xavier_uniform_(p)
        self.ei, self.ej, self.bias = (nn.Parameter(torch.zeros(1, d)) for _ in range(3))
        self.bn1, self.bn2, self.out, self.k, self.N = nn.BatchNorm1d(d), nn.BatchNorm1d(d), nn.Linear(d, 1), min(k, N), N

    def graph(self):
        e = F.normalize(self.emb.weight.detach(), dim=1)
        m = torch.zeros(self.N, self.N, dtype=torch.bool, device=e.device)
        m.scatter_(1, (e @ e.T).topk(self.k, 1)[1], True)
        return m | torch.eye(self.N, dtype=torch.bool, device=e.device)

    def forward(self, x):                                                   # x (B, N, w) -> (B, N)
        B, N, _ = x.shape
        h, e = self.lin(x), self.emb.weight
        a = ((h * self.ai).sum(-1) + (e * self.ei).sum(-1))[:, :, None] + ((h * self.aj).sum(-1) + (e * self.ej).sum(-1))[:, None, :]
        a = F.leaky_relu(a, 0.2).masked_fill(~self.graph(), float("-inf")).softmax(-1)
        z = F.relu(self.bn1((a @ h + self.bias).reshape(B * N, -1))).reshape(B, N, -1)
        z = F.relu(self.bn2((z * e).transpose(1, 2))).transpose(1, 2)
        return self.out(F.dropout(z, .2, self.training)).reshape(B, N)


class GDN:
    """B6 (Deng & Hooi 2021). Error scaled by its median and quartile range on TRAINING data (the public code uses the test set), mean of 4 samples."""
    name, w = "B6 GDN", 5

    def __init__(self, seed=0, steps=3000, k=15):
        self.seed, self.steps, self.k = seed, steps, k

    def fit(self, fd, worlds):
        torch.manual_seed(self.seed)
        g, R, ns = torch.Generator(DEV).manual_seed(self.seed), raws(fd, worlds), lengths(fd, worlds)
        net = GDNnet(R[0].shape[2], self.w, k=self.k).to(DEV)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(self.steps):
            x = sample(R, self.w + 1, 128, g, ns).transpose(1, 2)
            loss = F.mse_loss(net(x[..., :-1]), x[..., -1])
            opt.zero_grad(), loss.backward(), opt.step()
        net.eval()
        E = np.concatenate([self._err(net, r[:8])[usable(n[:8], r.shape[1])] for r, n in zip(R, ns)])
        q = np.percentile(E, [25, 50, 75], axis=0)
        return net, q[1], q[2] - q[0] + 1e-2

    def _err(self, net, r):
        with torch.no_grad():
            x = F.pad(r.transpose(1, 2), (self.w, 0), mode="replicate").unfold(2, self.w + 1, 1)           # (N, C, S, w+1)
            N, C, S, _ = x.shape
            out = []
            for i in range(0, N, 8):
                y = x[i:i + 8].transpose(1, 2).reshape(-1, C, self.w + 1)
                out.append(torch.cat([(net(z[..., :-1]) - z[..., -1]).abs() for z in y.split(4096)]).reshape(-1, S, C))
            return torch.cat(out).cpu().numpy().astype(float)

    def score(self, fd, m, b):
        r = torch.tensor(np.nan_to_num(b["raw"]), dtype=torch.float32, device=DEV)
        return to_windows(fd, np.maximum(moving((self._err(m[0], r) - m[1]) / m[2], 4), 0))


# ------------------------------------------------------------------------------------------------ B7
class PerWorld:
    """Draws the same number of rows from every world, all worlds in one operation (a Python loop over 235 patients took hours)."""

    def __init__(self, parts):
        self.n = torch.tensor([len(p) for p in parts], device=parts[0].device)
        self.at, self.x = torch.cat([self.n.new_zeros(1), self.n.cumsum(0)[:-1]]), torch.cat(parts)

    def rows(self, total, g):
        k = max(1, total // len(self.n))
        u = torch.rand((len(self.n), k), generator=g, device=self.n.device, dtype=torch.float64)
        return (self.at[:, None] + (u * self.n[:, None]).long().clamp_max(self.n[:, None] - 1)).reshape(-1)


class Supervised:
    """B7 (after Darvishi et al. 2023): a network estimates every sensor from the others; a classifier reads the residuals and names the
    faulty sensor. Trained on added bias, drift, noise and stuck faults (the paper's four kinds) in the training worlds."""
    name, KINDS = "B7 estimators + classifier", ("bias", "drift", "noise", "stuck")

    def __init__(self, seed=0, steps=3000):
        self.seed, self.steps = seed, steps

    def _in(self, fd, m, x):
        return torch.tensor(np.clip(np.nan_to_num((x - m[0]) / m[1]), -20, 20), dtype=torch.float32, device=DEV)

    def _res(self, est, x, mask):
        """Residual of every feature, estimated without the features of its own sensor. x (B, P), mask (M, P) True = own feature."""
        B, P = x.shape
        z = torch.cat([x[:, None] * ~mask, mask.float().expand(B, -1, -1)], -1)
        return x - (est(z) * mask).sum(1)

    def fit(self, fd, worlds):
        from caf.baselines.classic import pooled
        torch.manual_seed(self.seed)
        g = torch.Generator(DEV).manual_seed(self.seed)
        mu, sd, _, _ = pooled(fd, worlds)
        ms, P = (mu, sd), len(mu)
        mask = torch.tensor(np.stack([fd.owner == k for k in range(fd.M)]), device=DEV)
        H = [self._in(fd, ms, fd.flat(fd.data[w])[fd.data[w]["ok"]] if "ok" in fd.data[w] else fd.flat(fd.data[w]).reshape(-1, P)) for w in worlds]
        Q = [(self._in(fd, ms, x), torch.tensor(y, device=DEV)) for x, y in (fd.faulty[w] for w in worlds) if len(x)]
        net = lambda a, b: nn.Sequential(nn.Linear(a, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, b)).to(DEV)     # noqa: E731
        est, cls = net(2 * P, P), net(2 * P, fd.M + 1)
        H, Y = PerWorld(H), torch.cat([y for _, y in Q])
        Q = PerWorld([x for x, _ in Q])
        opt = torch.optim.Adam(est.parameters(), 1e-3)
        for _ in range(self.steps):
            x = H.x[H.rows(256, g)]
            loss = (self._res(est, x, mask) ** 2).mean()
            opt.zero_grad(), loss.backward(), opt.step()
        opt = torch.optim.Adam(cls.parameters(), 1e-3, weight_decay=1e-5)
        for _ in range(self.steps):
            h, i = H.x[H.rows(128, g)], Q.rows(128, g)
            x, y = torch.cat([h, Q.x[i]]), torch.cat([torch.full((len(h),), fd.M, device=DEV), Y[i]]).long()
            with torch.no_grad():
                r = self._res(est, x, mask)
            loss = F.cross_entropy(cls(torch.cat([x, r], -1)), y)
            opt.zero_grad(), loss.backward(), opt.step()
        return ms, est.eval(), cls.eval(), mask

    def score(self, fd, m, b):
        x = fd.flat(b)
        with torch.no_grad():
            z = self._in(fd, m[0], x.reshape(-1, x.shape[-1]))
            o = [cls for q in z.split(2048) for cls in [m[2](torch.cat([q, self._res(m[1], q, m[3])], -1)).log_softmax(-1)]]
        p = torch.cat(o).cpu().numpy().astype(float).reshape(*x.shape[:2], -1)
        s = np.maximum(p[..., :-1] - p[..., -1:] + 20, 0)                   # log odds of "sensor m" against "healthy", shifted to be positive
        return np.where(s >= s.max(-1, keepdims=True), s, 0.0)
