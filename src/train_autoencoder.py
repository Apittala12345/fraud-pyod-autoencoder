import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc

from pyod.models.auto_encoder import AutoEncoder


# ----------------------------
# Config (edit if needed)
# ----------------------------
DATA_PATH = os.path.join("data", "creditcard.csv")
OUTPUT_DIR = "outputs"
RANDOM_STATE = 42

# PyOD AutoEncoder settings (good defaults)
HIDDEN_NEURONS = [64, 32, 32, 64]   # encoder/decoder layers
EPOCHS = 20
BATCH_SIZE = 256
CONTAMINATION = 0.0017  # approx fraud rate in this dataset (can be tuned)


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def preprocess(df: pd.DataFrame):
    """
    Dataset columns:
    - V1..V28 (PCA transformed)
    - Time
    - Amount
    - Class (0=normal, 1=fraud)

    We train AE mostly on normal transactions, then score reconstruction errors.
    """

    # Features + label
    X = df.drop(columns=["Class"])
    y = df["Class"]

    # Scale 'Amount' and 'Time' along with PCA features (safe to scale all)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y.values, scaler


def train_autoencoder(X_train_norm: np.ndarray):
    """
    Train only on NORMAL transactions (Class=0)
    """
    clf = AutoEncoder(
    contamination=0.0017,          # keep your value (or set later)
    preprocessing=False,           # since YOU already preprocess/scaling
    lr=0.001,
    epoch_num=30,                  # ✅ correct name (instead of epochs)
    batch_size=256,
    optimizer_name="adam",
    random_state=42,
    verbose=1,
    hidden_neuron_list=[32, 16, 16, 32],   # ✅ correct name
    hidden_activation_name="relu",
    batch_norm=True,
    dropout_rate=0.2
)
    clf.fit(X_train_norm)
    return clf


def evaluate(clf, X_test: np.ndarray, y_test: np.ndarray):
    """
    PyOD outputs:
    - predict(): 0 for inlier, 1 for outlier
    - decision_function(): outlier scores (higher = more abnormal)
    """
    y_pred = clf.predict(X_test)
    scores = clf.decision_function(X_test)

    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred, digits=4))

    # ROC-AUC using anomaly scores
    roc = roc_auc_score(y_test, scores)
    print(f"\nROC-AUC (using anomaly scores): {roc:.4f}")

    # PR-AUC
    precision, recall, _ = precision_recall_curve(y_test, scores)
    pr_auc = auc(recall, precision)
    print(f"PR-AUC (using anomaly scores): {pr_auc:.4f}")

    return scores, roc, pr_auc


def save_outputs(scores, y_test):
    # Save scores
    out_csv = os.path.join(OUTPUT_DIR, "anomaly_scores.csv")
    pd.DataFrame({"y_true": y_test, "anomaly_score": scores}).to_csv(out_csv, index=False)

    # Simple histogram plot
    plt.figure()
    plt.hist(scores[y_test == 0], bins=50, alpha=0.7, label="Normal")
    plt.hist(scores[y_test == 1], bins=50, alpha=0.7, label="Fraud")
    plt.title("Reconstruction-based Anomaly Scores")
    plt.xlabel("Anomaly score (higher = more abnormal)")
    plt.ylabel("Count")
    plt.legend()
    out_png = os.path.join(OUTPUT_DIR, "score_histogram.png")
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()

    return out_csv, out_png


def write_manifest(roc, pr_auc):
    """
    Manifest file required by your assignment.
    We'll generate a simple JSON manifest describing environment + run.
    """
    manifest = {
        "project": "Fraud Detection with PyOD AutoEncoder",
        "dataset": "Kaggle Credit Card Fraud Detection (creditcard.csv)",
        "model": {
            "algorithm": "PyOD AutoEncoder",
            "hidden_neurons": HIDDEN_NEURONS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "contamination": CONTAMINATION
        },
        "metrics": {
            "roc_auc": float(roc),
            "pr_auc": float(pr_auc)
        }
    }

    out_manifest = os.path.join(OUTPUT_DIR, "manifest.json")
    with open(out_manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return out_manifest


def main():
    ensure_dirs()

    print("Loading dataset...")
    df = load_data(DATA_PATH)

    print("Preprocessing...")
    X_scaled, y, scaler = preprocess(df)

    # Split train/test (stratify keeps fraud ratio similar)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # Train only on normal
    X_train_norm = X_train[y_train == 0]

    print(f"Training samples (normal only): {X_train_norm.shape[0]}")
    print("Training AutoEncoder...")
    clf = train_autoencoder(X_train_norm)

    print("Evaluating...")
    scores, roc, pr_auc = evaluate(clf, X_test, y_test)

    print("Saving outputs...")
    out_csv, out_png = save_outputs(scores, y_test)
    out_manifest = write_manifest(roc, pr_auc)

    print("\nDONE ✅")
    print(f"- Scores saved: {out_csv}")
    print(f"- Plot saved:   {out_png}")
    print(f"- Manifest:     {out_manifest}")


if __name__ == "__main__":
    main()