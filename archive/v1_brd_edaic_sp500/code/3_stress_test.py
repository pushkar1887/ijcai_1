"""
Step 3 — Synthetic impulse-response stress test (Figure 2).

Fixes vs. original:
  - Base signal now comes from the HELD-OUT calibration chunk saved in
    Step 1, NOT from chunks[0] which was a training sample.  Testing on
    data seen during training inflated the RNN baselines' "noise chasing".
  - LSTM and GRU run with stateful inference (hidden state carried across
    timesteps) — see Step 2 notes for the full explanation.
"""

import os
import pickle
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import RNNModel, BRD, Kalman

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW_LEN = 5400   # 3 minutes at 30 FPS


def run_rnn_stateful(model, y_seq, device):
    """Stateful frame-by-frame inference — hidden state carried across frames."""
    model.eval()
    preds, hidden = [], None
    with torch.no_grad():
        for val in y_seq:
            inp = torch.FloatTensor([[[val]]]).to(device)
            out, hidden = model(inp, hidden)
            preds.append(out.item())
    return preds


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

    # ── Use the held-out chunk (never seen during training) ──────────────────
    if 'held_out_chunk' not in state:
        print("ERROR: 'held_out_chunk' not found in artifacts.\n"
              "Re-run Step 1 with the corrected 1_train_calibrate.py to regenerate.")
        return

    base_chunk = state['held_out_chunk']
    y_base = base_chunk['y'][:WINDOW_LEN]
    t      = np.arange(len(y_base)) / 30.0

    # ── Construct S2: Intermittent Noise ────────────────────────────────────
    np.random.seed(42)   # reproducibility
    y_s2   = y_base.copy()
    psi_s2 = np.zeros(len(y_base))

    bursts = [(900, 1200), (2400, 2700), (4200, 4500)]
    for start, end in bursts:
        y_s2[start:end]   += np.random.normal(0, 3.0, end - start)
        psi_s2[start:end]  = 1.0

    # ── Run inference ────────────────────────────────────────────────────────
    brd    = BRD(lambda_s=state['brd_param'])
    kalman = Kalman(Q=state['kal_param'])
    kalman.reset(y_s2[0])

    h_brd, h_unc        = [], []
    h_kal, h_kal_unc    = [], []

    for val, p in zip(y_s2, psi_s2):
        mu, sig = brd.step(val, p)
        h_brd.append(mu)
        h_unc.append(sig)
        h_kal.append(kalman.step(val))
        h_kal_unc.append(kalman.P)

    h_lstm = run_rnn_stateful(lstm, y_s2, DEVICE)
    h_gru  = run_rnn_stateful(gru,  y_s2, DEVICE)

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 10),
        gridspec_kw={'height_ratios': [2, 1]}
    )

    ax1.plot(t, y_s2, 'k.', markersize=2, alpha=0.3, label='Raw Input')
    ax1.plot(t, h_kal,  'r-',  alpha=0.7, label='Kalman')
    ax1.plot(t, h_lstm, 'g--', alpha=0.7, label='LSTM (stateful)')
    ax1.plot(t, h_gru,  'm:',  alpha=0.7, label='GRU (stateful)')
    ax1.plot(t, h_brd, color='dodgerblue', linewidth=2.5, alpha=0.9, label='BRD')
    ax1.fill_between(t, -5, 5, where=(psi_s2 > 0.5),
                     color='red', alpha=0.1, label='Injected Noise Zones')
    ax1.set_title("Scenario S2: Intermittent Noise Injection (held-out signal)",
                  fontsize=14)
    ax1.set_ylim(-4, 4)
    ax1.legend(loc='upper right', ncol=3)
    ax1.set_xlim(0, 180)
    ax1.grid(True, alpha=0.3)

    ax2.fill_between(t, 0, psi_s2, color='red', alpha=0.2, label='ψ (Instability)')
    ax2.plot(t, h_unc, 'b-', linewidth=2, label='BRD σ')
    ax2.plot(t, np.array(h_kal_unc) * 50, 'r--',
             linewidth=1.5, label='Kalman P (×50)')
    ax2.set_title("Dynamic Uncertainty Mechanism", fontsize=12)
    ax2.legend(loc='upper right')
    ax2.set_xlim(0, 180)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figure_5_scenario_S2.png", dpi=300)
    plt.close()
    print("Saved figure_5_scenario_S2.png")


if __name__ == "__main__":
    main()
