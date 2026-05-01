# src/app_streamlit.py
import streamlit as st
import joblib
import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# -------------------------------------------------------
# Paths
# -------------------------------------------------------
THIS_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
sys.path.insert(0, PROJECT_ROOT)

from explain import explain_instance
from adverse_action import generate_adverse_action

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "lgb_rich.joblib")

# -------------------------------------------------------
# Page config
# -------------------------------------------------------
st.set_page_config(page_title="XAI Credit Underwriting", layout="wide")

# -------------------------------------------------------
# Load artifact
# -------------------------------------------------------
@st.cache_data
def load_artifact():
    return joblib.load(MODEL_PATH)

# -------------------------------------------------------
# UI INPUTS (MUST MATCH raw_features)
# -------------------------------------------------------
def render_inputs():
    st.sidebar.header("👤 Applicant Details")

    data = {
        "age": st.sidebar.number_input("Age", 18, 90, 30),
        "gender": st.sidebar.selectbox("Gender", ["M", "F", "O"]),
        "employment_type": st.sidebar.selectbox(
            "Employment Type",
            ["salaried", "self_employed", "business", "unemployed"]
        ),
        "base_income": st.sidebar.number_input(
            "Monthly Income (₹)", 0, value=30000, step=1000
        ),
        "credit_util": st.sidebar.slider("Credit Utilization", 0.0, 1.0, 0.30),
        "total_loan_amount": st.sidebar.number_input(
            "Loan Amount Requested (₹)", 1000, value=50000, step=5000
        ),
        "tenure_months": st.sidebar.selectbox(
            "Loan Tenure (months)", [12, 24, 36, 48, 60]
        ),
        "purpose": st.sidebar.selectbox(
            "Loan Purpose",
            ["personal", "education", "home", "vehicle", "business", "medical"]
        ),
    }

    return pd.DataFrame([data])

# -------------------------------------------------------
# Feature engineering (SAME AS TRAINING)
# -------------------------------------------------------
def build_features(df):
    df = df.copy()
    df["loan_to_income"] = df["total_loan_amount"] / (df["base_income"] + 1)
    return df

# -------------------------------------------------------
# Preprocess for inference (CRITICAL)
# -------------------------------------------------------
def preprocess_for_inference(X_raw, artifact):
    # 1. Select only RAW FEATURES in correct order
    raw_features = artifact["raw_features"]
    X = X_raw[raw_features].copy()

    # 2. Feature engineering
    X = build_features(X)

    # 3. Encoding
    encoder = artifact["target_encoder"]
    X = encoder.transform(X)

    # 4. Scaling
    scaler = artifact["scaler"]
    num_cols = artifact["numeric_cols"]
    X[num_cols] = scaler.transform(X[num_cols])

    return X

# -------------------------------------------------------
# MAIN APP
# -------------------------------------------------------
def main():
    st.title("🏦 XAI Credit Underwriting Dashboard")

    artifact = load_artifact()
    model = artifact["model"]
    features = artifact["features"]

    X_raw = render_inputs()

    if not st.sidebar.button("📊 Score Application"):
        st.info("⬅️ Enter applicant details and click **Score Application**")
        return

    # Predict
    X_proc = preprocess_for_inference(X_raw, artifact)
    pd_score = float(model.predict(X_proc[features])[0])

    # Risk bands
    if pd_score < 0.25:
        decision = "LOW RISK"
        color = "green"
    elif pd_score < 0.50:
        decision = "MEDIUM RISK"
        color = "orange"
    else:
        decision = "HIGH RISK"
        color = "red"

    # ---------------------------------------------------
    # Display
    # ---------------------------------------------------
    st.subheader("📌 Risk Summary")
    st.metric("Probability of Default (PD)", f"{pd_score:.2%}")
    st.markdown(f"### 🧾 Decision: **:{color}[{decision}]**")

    # ---------------------------------------------------
    # Explanation
    # ---------------------------------------------------
    st.subheader("🧠 Why this decision?")
    inst_df = explain_instance(MODEL_PATH, X_raw, 0, True)

    col1, col2 = st.columns(2)

    with col1:
        st.write("Top risk drivers")
        st.dataframe(inst_df.head(5))

    with col2:
        fig, ax = plt.subplots()
        top = inst_df.reindex(
            inst_df["shap_value"].abs().sort_values(ascending=False).index
        ).head(8)
        ax.barh(top["feature"], top["shap_value"])
        ax.axvline(0, color="gray")
        st.pyplot(fig)

    # ---------------------------------------------------
    # Adverse Action
    # ---------------------------------------------------
    if decision == "HIGH RISK":
        st.subheader("⚠️ Adverse Action Explanation")
        notice = generate_adverse_action(inst_df, 3, "High PD")
        st.warning(notice)

# -------------------------------------------------------
if __name__ == "__main__":
    main()
