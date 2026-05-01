# src/explain.py
# ============================================================
# SHAP Explanation Utility (FINAL, BANK-GRADE)
# ============================================================

import joblib
import shap
import pandas as pd
import numpy as np
import os
FRIENDLY_NAMES = {
    "loan_to_income": "Loan amount relative to income",
    "credit_util": "Credit card utilization",
}


def explain_instance(
    model_path: str,
    X_df: pd.DataFrame,
    row_index: int = 0,
    return_df: bool = True
):
    # --------------------------------------------------
    # Load artifact
    # --------------------------------------------------
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    artifact = joblib.load(model_path)

    model = artifact["model"]
    features = artifact["features"]
    target_encoder = artifact.get("target_encoder")
    scaler = artifact.get("scaler")
    numeric_cols = artifact.get("numeric_cols", [])

    # --------------------------------------------------
    # Apply SAME preprocessing as training
    # --------------------------------------------------
    X_proc = X_df.copy()

    # Target encode categoricals
    if target_encoder is not None:
        X_proc = target_encoder.transform(X_proc)

    # Scale ONLY numeric columns used during training
    if scaler is not None and numeric_cols:
        try:
            X_proc[numeric_cols] = scaler.transform(X_proc[numeric_cols])
        except Exception as e:
            raise RuntimeError(f"Scaling failed: {e}")

    # Ensure feature order matches training
    missing = [c for c in features if c not in X_proc.columns]
    if missing:
        raise RuntimeError(f"Missing features after preprocessing: {missing}")

    X_proc = X_proc[features]

    # --------------------------------------------------
    # Build SHAP explainer
    # --------------------------------------------------
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_proc)
    except Exception as e:
        raise RuntimeError(f"Could not build SHAP explainer: {e}")

    # Binary classifier handling
    if isinstance(shap_values, list):
        shap_vals = shap_values[0]
    else:
        shap_vals = shap_values

    inst_vals = shap_vals[row_index]

    # --------------------------------------------------
    # Create explanation DataFrame
    # --------------------------------------------------
    inst_df = pd.DataFrame({
        "feature": features,
        "feature_value": X_proc.iloc[row_index].values,
        "shap_value": inst_vals
    }).sort_values("shap_value", ascending=False)

    if return_df:
        return inst_df.reset_index(drop=True)

    return None
