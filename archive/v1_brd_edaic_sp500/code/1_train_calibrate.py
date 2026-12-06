"""
Step 1 — Train baselines and calibrate safety layers.

Fixes vs. original:
  - RNNModel.forward() now returns (output, hidden) — training loop updated.
  - Kalman is calibrated to minimise its own MSE on a held-out clean
    validation chunk, NOT to match BRD's smoothness score.
  - Calibration chunk is held out from training data (no leakage).
  - BRD lambda_s grid-search now also uses the held-out chunk.
  - Hyperparameter defaults match the paper: lambda_f=8.0, lambda_c=1.0.
"""

import os
import glob
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import RNNModel, BRD, Kalman
from src.utils import load_openface_csv

# ── Configuration ──────────────────────────────────────────────────────────────
TRAIN_DIR   = "./data/train"
WINDOW_SEC  = 180          # 3-minute pseudo-sessions
FPS         = 30
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS      = 30
LR          = 0.005
TRAIN_LIMIT = 500          # cap for speed; remove for full run
# ───────────────────────────────────────────────────────────────────────────────


def load_and_chunk(directory):
    files = glob.glob(os.path.join(directory, "**", "*.csv"), recursive=True)
    chunks = []
    print(f"Processing {len(files)} training files...")
    window_len = WINDOW_SEC * FPS

    for f in files:
        _, y, psi = load_openface_csv(f)
        if y is None:
            continue
        for i in range(0, len(y) - window_len + 1, window_len):
            chunks.append({
                'y':   y[i:i + window_len],
                'psi': psi[i:i + window_len],
            })

    print(f"Generated {len(chunks)} sessions.")
    return chunks


def train_rnns(chunks):
    """Train LSTM and GRU on the supplied chunks."""
    lstm = RNNModel('LSTM').to(DEVICE)
    gru  = RNNModel('GRU').to(DEVICE)
    opt_l = torch.optim.Adam(lstm.parameters(), lr=LR)
    opt_g = torch.optim.Adam(gru.parameters(),  lr=LR)
    loss_fn = nn.MSELoss()

    subset = chunks[:TRAIN_LIMIT]
    # Shape: (N, T, 1)
    X_all = torch.stack([
        torch.FloatTensor(c['y']).unsqueeze(-1) for c in subset
    ]).to(DEVICE)
    X_in  = X_all[:, :-1, :]   # input  frames 0..T-2
    Y_tgt = X_all[:, 1:,  :]   # target frames 1..T-1

    for ep in range(EPOCHS):
        # LSTM
        opt_l.zero_grad()
        pred_l, _ = lstm(X_in)     # ← forward now returns (out, hidden)
        loss_l = loss_fn(pred_l, Y_tgt)
        loss_l.backward()
        opt_l.step()

        # GRU
        opt_g.zero_grad()
        pred_g, _ = gru(X_in)
        loss_g = loss_fn(pred_g, Y_tgt)
        loss_g.backward()
        opt_g.step()

        if ep % 5 == 0:
            print(f"  Epoch {ep:3d} | LSTM {loss_l.item():.4f} | GRU {loss_g.item():.4f}")

    return lstm, gru


def calibrate_brd(val_chunk):
    """
    Grid-search lambda_s to minimise tracking variance on a CLEAN segment
    (frames where psi < 0.1) of the held-out validation chunk.
    """
    clean_mask = val_chunk['psi'] < 0.1
    y_clean    = val_chunk['y'][clean_mask]

    best_ls, best_score = 1.0, float('inf')
    for ls in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]:
        engine = BRD(lambda_s=ls)   # uses paper defaults: lf=8.0, lc=1.0
        mus = [engine.step(y, p)[0]
               for y, p in zip(val_chunk['y'], val_chunk['psi'])]

        # Score = MSE vs clean signal on clean frames
        mus_clean = np.array(mus)[clean_mask]
        score = np.mean((mus_clean - y_clean) ** 2)
        if score < best_score:
            best_score, best_ls = score, ls

    return best_ls


def calibrate_kalman(val_chunk):
    """
    Grid-search Kalman Q to minimise its own MSE on clean frames of the
    held-out validation chunk.  This is INDEPENDENT of BRD — the original
    code wrongly calibrated Kalman to match BRD's smoothness score, which
    handicapped it artificially.
    """
    clean_mask = val_chunk['psi'] < 0.1
    y_clean    = val_chunk['y'][clean_mask]

    best_Q, best_mse = 0.001, float('inf')
    for q in [1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1]:
        engine = Kalman(Q=q)
        engine.reset(val_chunk['y'][0])
        outs = [engine.step(y) for y in val_chunk['y']]
        outs_clean = np.array(outs)[clean_mask]
        mse = np.mean((outs_clean - y_clean) ** 2)
        if mse < best_mse:
            best_mse, best_Q = mse, q

    return best_Q


def main():
    chunks = load_and_chunk(TRAIN_DIR)
    if not chunks:
        print("No data found. Check TRAIN_DIR.")
        return

    # ── Hold out the LAST chunk for calibration (never seen during training) ──
    cal_chunk    = chunks[-1]
    train_chunks = chunks[:-1]
    print(f"Training on {len(train_chunks)} chunks, calibrating on 1 held-out chunk.")

    # ── Train RNNs ─────────────────────────────────────────────────────────────
    print("\nTraining LSTM & GRU...")
    lstm, gru = train_rnns(train_chunks)

    # ── Calibrate safety layers ────────────────────────────────────────────────
    print("\nCalibrating BRD...")
    best_ls = calibrate_brd(cal_chunk)

    print("Calibrating Kalman (independent MSE minimisation)...")
    best_Q = calibrate_kalman(cal_chunk)

    print(f"\nCalibration complete. BRD lambda_s={best_ls}, Kalman Q={best_Q}")

    # ── Save ───────────────────────────────────────────────────────────────────
    state = {
        'lstm':      lstm.state_dict(),
        'gru':       gru.state_dict(),
        'brd_param': best_ls,
        'kal_param': best_Q,
        # Only save non-training chunks to avoid leaking train data into
        # the stress test (Step 3 uses these for a clean base signal).
        'held_out_chunk': cal_chunk,
    }
    with open('phase3_artifacts.pkl', 'wb') as f:
        pickle.dump(state, f)
    print("Artifacts saved to phase3_artifacts.pkl")


if __name__ == "__main__":
    main()
