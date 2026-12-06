import pandas as pd
import numpy as np


def load_openface_csv(filepath):
    """
    Parses an OpenFace CSV into:
        timestamps : np.ndarray of float
        y          : np.ndarray — Z-normalised mean AU intensity (State stream)
        psi        : np.ndarray — smoothed 1-confidence (Instability stream)

    Returns (None, None, None) on any parse failure.
    """
    try:
        df = pd.read_csv(filepath, skipinitialspace=True)

        if 'confidence' not in df.columns:
            return None, None, None

        # --- Instability stream (ψ) ---
        psi = 1.0 - df['confidence'].values.clip(0.0, 1.0)
        psi = (pd.Series(psi)
               .rolling(window=5, center=True, min_periods=1)
               .mean()
               .fillna(0)
               .values)

        # --- State stream (y) ---
        au_cols = [c for c in df.columns if 'AU' in c and '_r' in c]
        if not au_cols:
            return None, None, None

        y = df[au_cols].mean(axis=1).values
        std = y.std()
        y = (y - y.mean()) / (std if std > 1e-6 else 1.0)

        timestamps = df['timestamp'].values if 'timestamp' in df.columns else np.arange(len(y))

        return timestamps, y, psi

    except Exception:
        return None, None, None
