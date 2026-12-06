"""
Step 2 — Per-patient trajectory visualisation.

Fix vs. original:
  - LSTM and GRU now carry hidden state across timesteps during inference.
    Previously each frame was fed as a fresh single-step input, resetting
    hidden state to zeros every call and making the RNN behave like a
    stateless MLP.
"""

import os
import glob
import pickle
import sys

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import RNNModel, BRD, Kalman
from src.utils import load_openface_csv

EVAL_DIR = "./data/test"
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGETS  = {'308': 'Depressed (Patient 308)', '307': 'Healthy (Patient 307)'}


def run_rnn_stateful(model, y_seq, device):
    """
    Run an RNNModel frame-by-frame while CARRYING hidden state between
    frames.  Returns a list of scalar predictions (one per frame).

    The original code called model(single_frame_tensor) in a loop, which
    implicitly initialised hidden to zeros on every call — making the
    recurrent layers stateless.
    """
    model.eval()
    predictions = []
    hidden = None   # will be carried across all timesteps

    with torch.no_grad():
        for val in y_seq:
            # Shape: (batch=1, seq_len=1, features=1)
            inp = torch.FloatTensor([[[val]]]).to(device)
            out, hidden = model(inp, hidden)   # ← pass hidden back in
            predictions.append(out.item())

    return predictions


def main():
    if not os.path.exists('phase3_artifacts.pkl'):
        print("Run Step 1 first.")
        return

    with open('phase3_artifacts.pkl', 'rb') as f:
        state = pickle.load(f)

    lstm = RNNModel('LSTM').to(DEVICE)
    gru  = RNNModel('GRU').to(DEVICE)
    lstm.load_state_dict(state['lstm'])
    gru.load_state_dict(state['gru'])

    files = glob.glob(os.path.join(EVAL_DIR, "**", "*.csv"), recursive=True)

    for f in files:
        pid = os.path.basename(f).split('_')[0]
        if pid not in TARGETS:
            continue

        print(f"Generating figure for patient {pid}...")
        t_raw, y, psi = load_openface_csv(f)
        if y is None:
            print(f"  Could not load {f}, skipping.")
            continue

        # Find worst 3-minute window (highest cumulative instability)
        win_size  = 5400
        start_idx = 0
        if len(y) > win_size:
            rolling_sum = pd.Series(psi).rolling(window=win_size).sum()
            start_idx   = max(0, int(rolling_sum.idxmax()) - win_size + 1)

        y_win   = y[start_idx:start_idx + win_size]
        psi_win = psi[start_idx:start_idx + win_size]
        t_win   = t_raw[start_idx:start_idx + win_size]

        # ── BRD ────────────────────────────────────────────────────────────────
        brd = BRD(lambda_s=state['brd_param'])
        h_brd, h_unc = [], []
        for val, p in zip(y_win, psi_win):
            mu, sig = brd.step(val, p)
            h_brd.append(mu)
            h_unc.append(sig)

        # ── Kalman ─────────────────────────────────────────────────────────────
        kalman = Kalman(Q=state['kal_param'])
        kalman.reset(y_win[0])
        h_kal, h_kal_unc = [], []
        for val in y_win:
            h_kal.append(kalman.step(val))
            h_kal_unc.append(kalman.P)

        # ── LSTM & GRU — stateful inference ───────────────────────────────────
        h_lstm = run_rnn_stateful(lstm, y_win, DEVICE)
        h_gru  = run_rnn_stateful(gru,  y_win, DEVICE)

        # ── Plot ───────────────────────────────────────────────────────────────
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(18, 12),
            gridspec_kw={'height_ratios': [2, 1]}
        )

        ax1.plot(t_win, y_win, 'k.', markersize=2.5, alpha=0.35, label='Raw Input')
        ax1.plot(t_win, h_kal,  'r-',  alpha=0.8, linewidth=1,   label='Kalman')
        ax1.plot(t_win, h_lstm, 'g--', alpha=0.8, linewidth=1,   label='LSTM (stateful)')
        ax1.plot(t_win, h_gru,  'm:',  alpha=0.8, linewidth=1.5, label='GRU (stateful)')
        ax1.plot(t_win, h_brd, color='dodgerblue', linewidth=2.5, alpha=0.9, label='BRD')
        ax1.fill_between(t_win, -4, 4, where=(psi_win > 0.5),
                         color='red', alpha=0.08, label='High Instability (ψ>0.5)')
        ax1.set_title(f"Clinical Trajectory: {TARGETS[pid]}", fontsize=16)
        ax1.legend(loc='upper right', ncol=5)
        ax1.set_ylim(-3, 3)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(t_win[0], t_win[-1])

        ax2.fill_between(t_win, 0, psi_win, color='gray', alpha=0.3, label='ψ (Instability)')
        ax2.plot(t_win, h_unc, 'b-', linewidth=2, label='BRD σ')
        ax2.plot(t_win, np.array(h_kal_unc) * 50, 'r--',
                 linewidth=1.5, label='Kalman P (×50)')
        ax2.set_title("Uncertainty Response", fontsize=14)
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim(t_win[0], t_win[-1])

        plt.tight_layout()
        out_path = f"figure_patient_{pid}.png"
        plt.savefig(out_path, dpi=300)
        plt.close()
        print(f"  Saved {out_path}")


if __name__ == "__main__":
    main()
