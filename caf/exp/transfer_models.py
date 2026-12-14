"""Independent adaptations of paper mechanisms. No upstream repository imports."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GraphForecast(nn.Module):
    """Deng & Hooi, Eqs. 3–10. Dense masked attention, shared one-step readout."""
    def __init__(self, n, k):
        super().__init__()
        self.k = k
        self.e = nn.Parameter(torch.randn(n, 64) / 8)
        self.history = nn.Linear(5, 64, bias=False)
        self.attention = nn.Linear(128, 2, bias=False)
        # Layer normalization per node prevents inter-node mixing in the self-only control.
        self.readout = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64),
                                     nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, seq):
        z = self.history(seq[:, -6:-1].transpose(1, 2))
        emb = self.e.expand_as(z)
        if self.k:
            unit = F.normalize(self.e.detach())
            sim = unit @ unit.T
            sim.fill_diagonal_(2)
            neighbors = sim.topk(self.k + 1).indices
            mask = torch.zeros_like(sim, dtype=torch.bool).scatter_(1, neighbors, True)
            left, right = self.attention(torch.cat([z, emb], -1)).unbind(-1)
            logits = F.leaky_relu(left[:, :, None] + right[:, None, :], .2)
            z = logits.masked_fill(~mask, -torch.inf).softmax(-1) @ z
        return (self.readout(F.relu(z) * emb).squeeze(-1),)


class TwoPass(nn.Module):
    """TranAD-inspired self-conditioning. Native Transformer blocks with layer norms."""
    def __init__(self, n):
        super().__init__()
        width = 2 * n
        phase = torch.arange(10)[:, None] * torch.exp(-math.log(10000) * torch.arange(n) / n)
        self.register_buffer("position", torch.stack([phase.sin(), phase.cos()], -1).flatten(1))
        self.encoder = nn.TransformerEncoderLayer(width, n, 16, .1, batch_first=True)
        self.heads = nn.ModuleList(nn.TransformerDecoderLayer(width, n, 16, .1, batch_first=True)
                                   for _ in range(2))
        self.out = nn.Sequential(nn.Linear(width, n), nn.Sigmoid())

    def forward(self, seq):
        query = seq[:, -1:].repeat(1, 1, 2)
        context = torch.zeros_like(seq)
        estimates = []
        for decoder in self.heads:
            inputs = torch.cat([seq, context], -1) * math.sqrt(seq.size(-1)) + self.position
            estimate = self.out(decoder(query, self.encoder(inputs)))
            estimates.append(estimate[:, 0])
            context = (seq - estimate).square()
        return tuple(estimates)


def classical(x):
    n = x.shape[-1]
    cov = np.cov(x.reshape(-1, n), rowvar=False)
    precision = np.linalg.inv(cov + 1e-3 * np.eye(n))
    eig, vec = np.linalg.eigh(cov)
    keep = 1 + np.searchsorted(eig[::-1].cumsum(), .90 * eig.sum())
    residual = np.eye(n) - vec[:, -keep:] @ vec[:, -keep:].T
    # SPE reduction along coordinate i = (R x)_i^2 / R_ii.
    rbc = residual / np.sqrt(residual.diagonal().clip(1e-10))
    # x_i minus its conditional mean = (precision x)_i / precision_ii.
    cond = precision / precision.diagonal()
    return dict(pca=rbc.astype('f'), conditional=cond.astype('f'))


def batches(x, device):
    # Every run is windowed separately. Four predictions end at ticks 16–19, 20–23, ...
    seq = torch.as_tensor(x, device=device).unfold(1, 10, 1)[:, 7:].transpose(-1, -2)
    return seq.reshape(-1, 10, x.shape[-1]).contiguous()


def train(name, seed, x, device):
    torch.manual_seed(seed)
    two = name == "tran"
    net = (TwoPass(x.shape[-1]) if two else GraphForecast(x.shape[-1], 15 if name == 'graph' else 0))
    net.to(device)
    optim = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-5)
    seq = batches(x, device)
    losses = []
    for epoch in range(1, 6 if two else 11):
        total = 0.
        for idx in torch.randperm(len(seq), device=device).split(256):
            z = seq[idx]
            estimates = net(z)
            err = [F.mse_loss(p, z[:, -1]) for p in estimates]
            loss = err[0] if not two else err[0]/epoch + (1 - 1/epoch) * err[1]
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total = total + loss.detach() * len(z)
        losses.append(float(total / len(seq)))
        assert math.isfinite(losses[-1])
    return net.eval(), losses


@torch.no_grad()
def predict(net, x, device):
    seq = batches(x, device)
    out = []
    for z in seq.split(512):
        out.append(torch.stack([(y - z[:, -1]).abs() for y in net(z)], 1))
    a = torch.cat(out).reshape(len(x), -1, 4, len(out[0][0]), x.shape[-1])
    return a.mean(2).permute(2, 0, 1, 3).cpu().numpy()
