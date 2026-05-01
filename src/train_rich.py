# src/train_rich.py
# ============================================================
# XAI Credit Underwriting — CLEAN, STABLE TRAINING SCRIPT
# ============================================================

import os
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
from category_encoders import TargetEncoder

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------
DATA_PATH = "data/raw/synthetic_rich.csv"
MODEL_OUT = "models/lgb_rich.joblib"

# ------------------------------------------------------------
# Inference-safe feature contract (VERY IMPORTANT)
# ------------------------------------------------------------
INFERENCE_FEATURES = [
    "age",
    "gender",
    "employment_type",
    "base_income",
    "credit_util",
    "total_loan_amount",
    "tenure",
    "purpose",
]

CATEGORICAL_COLS = [
    "gender",
    "employment_type",
    "purpose",
]

NUMERIC_COLS = [
    "age",
    "base_income",
    "credit_util",
    "total_loan_amount",
    "tenure",
]

TARGET = "default"

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------
def load_data():
    df = pd.read_csv(DATA_PATH)

    missing = set(INFERENCE_FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in dataset: {missing}")

    return df

# ------------------------------------------------------------
# Train model
# ------------------------------------------------------------
def train():
    df = load_data()

    X = df[INFERENCE_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    # --------------------------------------------------------
    # Target Encoding (fit ONLY on training)
    # --------------------------------------------------------
    encoder = TargetEncoder(cols=CATEGORICAL_COLS, smoothing=0.5)
    X_train_enc = encoder.fit_transform(X_train, y_train)
    X_test_enc = encoder.transform(X_test)

    # --------------------------------------------------------
    # Scale numeric features
    # --------------------------------------------------------
    scaler = StandardScaler()
    X_train_enc[NUMERIC_COLS] = scaler.fit_transform(X_train_enc[NUMERIC_COLS])
    X_test_enc[NUMERIC_COLS] = scaler.transform(X_test_enc[NUMERIC_COLS])

    # --------------------------------------------------------
    # LightGBM
    # --------------------------------------------------------
    train_ds = lgb.Dataset(X_train_enc, label=y_train)
    valid_ds = lgb.Dataset(X_test_enc, label=y_test)

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 48,
        "min_data_in_leaf": 50,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "seed": 42,
        "verbose": -1,
    }

    print("🚀 Training LightGBM model...")

    model = lgb.train(
        params,
        train_ds,
        num_boost_round=400,
        valid_sets=[valid_ds],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )

    # --------------------------------------------------------
    # Evaluation
    # --------------------------------------------------------
    preds = model.predict(X_test_enc)
    auc = roc_auc_score(y_test, preds)
    brier = brier_score_loss(y_test, preds)

    print("✅ Training complete")
    print(f"   AUC     : {auc:.4f}")
    print(f"   Brier   : {brier:.4f}")
    print(f"   PD mean : {preds.mean():.3f}")

    # --------------------------------------------------------
    # Save artifact (STREAMLIT SAFE)
    # --------------------------------------------------------
    artifact = {
        "model": model,
        "features": INFERENCE_FEATURES,
        "categorical_cols": CATEGORICAL_COLS,
        "numeric_cols": NUMERIC_COLS,
        "target_encoder": encoder,
        "scaler": scaler,
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump(artifact, MODEL_OUT)

    print(f"💾 Model saved to {MODEL_OUT}")

# ------------------------------------------------------------
if __name__ == "__main__":
    train()
