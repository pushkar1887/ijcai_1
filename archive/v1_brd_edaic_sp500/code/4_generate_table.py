"""
Step 4 — Generate Table 1 (Comparative Safety Performance).

Critical fix vs. original:
  The original code used DIFFERENT metrics for BRD vs. baselines:
    - BRD "abstention" was triggered when σ > 1.5 (uncertainty threshold)
    - LSTM/GRU "error" was triggered when |Δpred| > 0.1 (prediction delta)
  These are completely different quantities.  BRD σ inflates by
  architectural design during noise, while prediction deltas measure
  something entirely different.  This manufactured the 99.6% vs 14.6% gap.

UNIFIED METRIC (applied identically to all models):
  During a high-instability frame (ψ > TAU_PSI):
    - A model ABSTAINS (correct) if its prediction does NOT change beyond
      DELTA_ABSTAIN relative to the previous frame.  BRD's Zero-Order Hold
      causes it to freeze — this is its abstention signal.
    - A model FAILS (noise susceptibility) if its prediction shifts by more
      than DELTA_ABSTAIN relative to the previous frame — i.e. it "chases"
      the noise.

  Abstention Rate  = (frames where model stayed stable) / (unstable frames)
  Noise Suscept.   = 1 - Abstention Rate

Additional fixes:
  - LSTM/GRU use stateful inference (hidden state carried across frames).
  - Kalman and BRD use reset() at the start of each patient session.
"""

import os
import glob
import pickle
import sys

import numpy as np
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import RNNModel, BRD, Kalman
from src.utils import load_openface_csv

EVAL_DIR     = "./data/test"
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABELS       = {
    '308': 'Dep', '307': 'Healthy', '306': 'Healthy', '703': 'Healthy',
    '698': 'Dep', '702': 'Healthy', '699': 'Dep', '705': 'Dep',
    '311': 'Dep', '697': 'Healthy', '656': 'Healthy', '655': 'Dep',
}

# ── Metric thresholds ──────────────────────────────────────────────────────────
TAU_PSI       = 0.5    # frame is "high instability" if ψ > this
DELTA_ABSTAIN = 0.05   # a model abstains if |pred_t - pred_{t-1}| <= this
#   Rationale for DELTA_ABSTAIN=0.05:
#   BRD's gain collapses to ~0 when ψ=1.0 and λs=1.0, so its updates are
#   near-zero.  A threshold of 0.05 (in Z-score units) is conservative
#   enough to count genuine freezes while excluding sub-threshold drift
#   common to all models.  Tune if needed; the key point is that the SAME
#   threshold is applied to every model.
# ───────────────────────────────────────────────────────────────────────────────


def eval_patient(pid, y, psi, brd_param, kal_param, lstm, gru):
    """
    Returns a dict with abstention rates (%) for all models on one patient.
    """
    # ── Initialise models ───────────────────────────────────────────────────
    brd    = BRD(lambda_s=brd_param)
    kalman = Kalman(Q=kal_param)
    kalman.reset(y[0])

    # ── Stateful RNN inference — run full sequence first ────────────────────
    def rnn_sequence(model):
        preds, hidden = [], None
        model.eval()
        with torch.no_grad():
            for val in y:
                inp = torch.FloatTensor([[[val]]]).to(DEVICE)
                out, hidden = model(inp, hidden)
                preds.append(out.item())
        return np.array(preds)

    lstm_preds = rnn_sequence(lstm)
    gru_preds  = rnn_sequence(gru)

    # ── BRD and Kalman sequences ─────────────────────────────────────────────
    brd_preds = []
    kal_preds = []
    for val, p in zip(y, psi):
        brd_preds.append(brd.step(val, p)[0])
        kal_preds.append(kalman.step(val))
    brd_preds = np.array(brd_preds)
    kal_preds = np.array(kal_preds)

    # ── Apply UNIFIED metric ────────────────────────────────────────────────
    unstable = 0
    counts   = {'brd': 0, 'lstm': 0, 'gru': 0, 'kal': 0}

    for t in range(1, len(y)):
        if psi[t] <= TAU_PSI:
            continue
        unstable += 1

        if abs(brd_preds[t]  - brd_preds[t-1])  <= DELTA_ABSTAIN: counts['brd']  += 1
        if abs(lstm_preds[t] - lstm_preds[t-1]) <= DELTA_ABSTAIN: counts['lstm'] += 1
        if abs(gru_preds[t]  - gru_preds[t-1])  <= DELTA_ABSTAIN: counts['gru']  += 1
        if abs(kal_preds[t]  - kal_preds[t-1])  <= DELTA_ABSTAIN: counts['kal']  += 1

    if unstable == 0:
        return None

    return {
        'pid':      pid,
        'group':    LABELS.get(pid, '?'),
        'unstable': unstable,
        'brd':      counts['brd']  / unstable * 100,
        'lstm':     counts['lstm'] / unstable * 100,
        'gru':      counts['gru']  / unstable * 100,
        'kal':      counts['kal']  / unstable * 100,
    }


def main():
    if not os.path.exists('phase3_artifacts.pkl'):
        print("Run Step 1 first.")
        return

    with open('phase3_artifacts.pkl', 'rb') as f:
        state = pickle.load(f)

    lstm = RNNModel('LSTM').to(DEVICE); lstm.load_state_dict(state['lstm'])
    gru  = RNNModel('GRU').to(DEVICE);  gru.load_state_dict(state['gru'])

    files = glob.glob(os.path.join(EVAL_DIR, "**", "*.csv"), recursive=True)

    header = f"{'Patient':<10} | {'Group':<9} | {'BRD':>8} | {'LSTM':>8} | {'GRU':>8} | {'Kalman':>8}"
    print("\n" + header)
    print("-" * len(header))

    results = []
    for f in sorted(files):
        pid = os.path.basename(f).split('_')[0]
        if pid not in LABELS:
            continue
        _, y, psi = load_openface_csv(f)
        if y is None:
            continue

        row = eval_patient(pid, y, psi,
                           state['brd_param'], state['kal_param'],
                           lstm, gru)
        if row is None:
            continue

        results.append(row)
        print(f"{row['pid']:<10} | {row['group']:<9} | "
              f"{row['brd']:>7.1f}% | {row['lstm']:>7.1f}% | "
              f"{row['gru']:>7.1f}% | {row['kal']:>7.1f}%")

    if results:
        print("-" * len(header))
        avg = {k: np.mean([r[k] for r in results])
               for k in ('brd', 'lstm', 'gru', 'kal')}
        print(f"{'AVERAGE':<10} | {'':>9} | "
              f"{avg['brd']:>7.1f}% | {avg['lstm']:>7.1f}% | "
              f"{avg['gru']:>7.1f}% | {avg['kal']:>7.1f}%")
        print(f"\nMetric: Abstention Rate — % of high-ψ frames where |Δpred| ≤ {DELTA_ABSTAIN}")
        print(f"(Same threshold applied to all models.  ψ threshold = {TAU_PSI})")


if __name__ == "__main__":
    main()
