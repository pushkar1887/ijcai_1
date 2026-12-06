import torch
import torch.nn as nn
import numpy as np


class BRD:
    """
    Belief Refinement Dynamics safety layer.

    Hyperparameters match Section 4.4 of the paper:
        lambda_s = 1.0  (sensitivity)
        lambda_f = 8.0  (inflation rate)   ← was wrongly 2.0 in original code
        lambda_c = 1.0  (viscosity / update rate) ← was wrongly 0.5 in original code
    """
    def __init__(self, lambda_s=1.0, lambda_f=8.0, lambda_c=1.0):
        self.ls = lambda_s
        self.lf = lambda_f
        self.lc = lambda_c
        self.mu = 0.0
        self.sig = 1.0

    def reset(self):
        self.mu = 0.0
        self.sig = 1.0

    def step(self, y, psi):
        # Stage 1: Adaptive State Fidelity (Eq. 1)
        alpha = 1.0 / (1.0 + self.ls * psi)

        # Stage 2: Epistemic Inflation (Eq. 2)
        sig_prior = self.sig + (self.lf * psi)

        # Stage 3: Gated Belief Update (Eq. 3)
        self.mu += self.lc * alpha * (y - self.mu)

        # Stage 4: Uncertainty Contraction (Algorithm 1 line 13)
        self.sig = sig_prior * np.exp(-alpha)

        return self.mu, self.sig


class Kalman:
    """Standard 1-D Kalman filter baseline."""
    def __init__(self, Q=0.001, R=0.1):
        self.Q = Q
        self.R = R
        self.x = 0.0
        self.P = 1.0

    def reset(self, init_val=0.0):
        self.x = init_val
        self.P = 1.0

    def step(self, z):
        # Predict
        x_pred = self.x
        P_pred = self.P + self.Q
        # Update
        K = P_pred / (P_pred + self.R)
        self.x = x_pred + K * (z - x_pred)
        self.P = (1 - K) * P_pred
        return self.x


class RNNModel(nn.Module):
    """
    Stacked LSTM or GRU (2 layers, 64 hidden units) for sequence-to-sequence
    next-step prediction. forward() accepts an input sequence of shape
    (batch, seq_len, 1) and returns predictions of shape (batch, seq_len, 1).
    """
    def __init__(self, model_type='LSTM'):
        super().__init__()
        if model_type == 'LSTM':
            self.rnn = nn.LSTM(1, 64, num_layers=2, batch_first=True)
        else:
            self.rnn = nn.GRU(1, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, 1)
        self.model_type = model_type

    def forward(self, x, hidden=None):
        out, hidden = self.rnn(x, hidden)
        return self.head(out), hidden
