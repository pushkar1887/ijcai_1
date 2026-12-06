"""
Step 5 — Behavioural Pattern Attribution (BPA) interpretability analysis.

Fixes vs. original:
  - BRD hyperparameters corrected to match paper: lambda_f=8.0, lambda_c=1.0
    (original used lambda_f=2.0, lambda_c=0.5).
  - BRD state is explicitly reset between patients (brd.reset()) to prevent
    belief state bleeding across unrelated sessions.
  - load_openface_csv imported from src.utils (single source of truth) rather
    than being redefined inline with slightly different behaviour.
  - K-Means cluster assignment now prints distance to both centroids for
    interpretability.
"""

import os
import glob
import pickle
import sys

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models import BRD
from src.utils import load_openface_csv

# ── Configuration ──────────────────────────────────────────────────────────────
TRAIN_DIR       = "./data/train"
TEST_DIR        = "./data/test"
TARGET_PATIENTS = ['308', '307']
# ───────────────────────────────────────────────────────────────────────────────


def extract_brd_features(file_list, brd_param):
    """
    Run BRD on each file and extract three interpretable features from the
    refined belief sequence µ_t (only on TRUST frames where ψ < 0.5).

    Returns:
        features : np.ndarray shape (N, 3)
        ids      : list of patient-ID strings
    """
    features, ids = [], []
    print(f"Extracting features from {len(file_list)} files...")

    for f in file_list:
        pid = os.path.basename(f).split('_')[0]
        _, y, psi = load_openface_csv(f)
        if y is None or len(y) < 100:
            continue

        # Fresh BRD state per patient
        brd = BRD(lambda_s=brd_param)   # uses corrected defaults lf=8.0, lc=1.0
        brd.reset()

        mus = []
        for val, p in zip(y, psi):
            mu, sig = brd.step(val, p)
            # Only include frames where BRD issues TRUST
            if p < 0.5:
                mus.append(mu)

        if len(mus) < 30:
            continue   # not enough clean frames

        mus = np.array(mus)
        f_mean = np.mean(mus)
        f_std  = np.std(mus)
        f_vel  = np.mean(np.abs(np.diff(mus)))

        features.append([f_mean, f_std, f_vel])
        ids.append(pid)

    return np.array(features) if features else np.empty((0, 3)), ids


def main():
    # ── Load calibrated BRD parameter ────────────────────────────────────────
    brd_param = 1.0   # paper default
    if os.path.exists('phase3_artifacts.pkl'):
        with open('phase3_artifacts.pkl', 'rb') as f:
            state = pickle.load(f)
        brd_param = state.get('brd_param', 1.0)
        print(f"Loaded calibrated BRD lambda_s = {brd_param}")
    else:
        print(f"Artifacts not found. Using default lambda_s = {brd_param}")

    # ── Training population features ─────────────────────────────────────────
    train_files = glob.glob(os.path.join(TRAIN_DIR, "**", "*.csv"), recursive=True)
    if not train_files:
        print(f"No CSV files found in {TRAIN_DIR}.")
        return

    X_train, train_ids = extract_brd_features(train_files, brd_param)
    if len(X_train) == 0:
        print("No valid training features extracted.")
        return

    # ── K-Means on population (unsupervised) ─────────────────────────────────
    print(f"\nFitting K-Means on {len(X_train)} sessions (population norm)...")
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    kmeans.fit(X_train)

    # Identify which cluster is "Healthy" (higher dynamic range = higher f_std)
    c0_std, c1_std = kmeans.cluster_centers_[0][1], kmeans.cluster_centers_[1][1]
    if c0_std > c1_std:
        healthy_idx, depressed_idx = 0, 1
    else:
        healthy_idx, depressed_idx = 1, 0

    cluster_map = {
        healthy_idx:   'Healthy (High Expressivity)',
        depressed_idx: 'Depressed (Flat Affect)',
    }
    print(f"Cluster assignment: {cluster_map}")

    # ── Belief Population Analysis (BPA) centroid table ──────────────────────
    print("\n=== BPA: Cluster Centroids ===")
    feat_names = ['Mean Expressivity', 'Dynamic Range (std)', 'Velocity']
    header = f"{'Feature':<25} | {'Healthy':>18} | {'Depressed':>18}"
    print(header)
    print("-" * len(header))
    for i, name in enumerate(feat_names):
        h = kmeans.cluster_centers_[healthy_idx][i]
        d = kmeans.cluster_centers_[depressed_idx][i]
        print(f"{name:<25} | {h:>18.4f} | {d:>18.4f}")

    # ── Evaluate target patients ──────────────────────────────────────────────
    test_files = glob.glob(os.path.join(TEST_DIR, "**", "*.csv"), recursive=True)
    target_files = [
        f for f in test_files
        if any(t in os.path.basename(f) for t in TARGET_PATIENTS)
    ]

    if not target_files:
        print("\nWarning: target patients not found in TEST_DIR.")
        return

    X_targets, target_ids = extract_brd_features(target_files, brd_param)
    if len(X_targets) == 0:
        print("No valid features for target patients.")
        return

    predictions = kmeans.predict(X_targets)
    dists       = kmeans.transform(X_targets)   # distance to each centroid

    print("\n=== Patient Classification (Safety Interface) ===")
    for i, pid in enumerate(target_ids):
        label      = cluster_map[predictions[i]]
        dist_h     = dists[i][healthy_idx]
        dist_d     = dists[i][depressed_idx]
        conf_gap   = abs(dist_h - dist_d)
        print(f"\nPatient {pid}:")
        print(f"  Predicted class : {label}")
        print(f"  Dist → Healthy  : {dist_h:.4f}")
        print(f"  Dist → Depressed: {dist_d:.4f}")
        print(f"  Confidence gap  : {conf_gap:.4f}")

    # ── PCA visualisation ─────────────────────────────────────────────────────
    pca = PCA(n_components=2)
    X_all      = np.vstack([X_train, X_targets])
    X_all_pca  = pca.fit_transform(X_all)
    X_tr_pca   = X_all_pca[:len(X_train)]
    X_tg_pca   = X_all_pca[len(X_train):]

    train_labels = kmeans.predict(X_train)

    fig, ax = plt.subplots(figsize=(9, 7))
    colors = {healthy_idx: 'steelblue', depressed_idx: 'tomato'}
    for ci, cname in cluster_map.items():
        mask = train_labels == ci
        ax.scatter(X_tr_pca[mask, 0], X_tr_pca[mask, 1],
                   c=colors[ci], alpha=0.35, s=20, label=f"Train – {cname}")

    markers = ['*', 'D']
    for i, pid in enumerate(target_ids):
        ci    = predictions[i]
        label = cluster_map[ci]
        ax.scatter(X_tg_pca[i, 0], X_tg_pca[i, 1],
                   c=colors[ci], s=220, marker=markers[i % 2],
                   edgecolors='black', linewidths=1.2,
                   label=f"Patient {pid} ({label})", zorder=5)

    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Semantic Mapping via BPA Safety Interface\n"
                 "(BRD features on TRUST frames only)")
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("figure_bpa_manifold.png", dpi=300)
    plt.close()
    print("\nSaved figure_bpa_manifold.png")


if __name__ == "__main__":
    main()
