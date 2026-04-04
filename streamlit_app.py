import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ── Load model and scaler ─────────────────────────────────────────────────────
model        = joblib.load('models/model.pkl')
scaler       = joblib.load('models/scaler.pkl')
feature_cols = joblib.load('models/feature_cols.pkl')

with open('models/metadata.json') as f:
    metadata = json.load(f)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")

st.title("📉 Customer Churn Prediction")
st.markdown("Predict whether a customer is likely to churn based on their details.")
st.divider()

# ── Sidebar — Model Info ──────────────────────────────────────────────────────
st.sidebar.title("Model Info")
st.sidebar.markdown(f"**Model:** {metadata['best_model']}")
st.sidebar.markdown(f"**ROC-AUC:** {metadata['results']['XGBoost']['roc_auc']}")
st.sidebar.markdown(f"**F1 Score:** {metadata['results']['XGBoost']['f1']}")
st.sidebar.divider()
st.sidebar.markdown("**Top Churn Drivers**")
st.sidebar.markdown("1. Contract Type")
st.sidebar.markdown("2. Tech Support")
st.sidebar.markdown("3. Tenure")

# ── Input Form ────────────────────────────────────────────────────────────────
st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=35)

    tenure = st.number_input("Tenure (months)", min_value=0, max_value=130, value=12)

    monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0,
                                       max_value=200.0, value=70.0, step=0.5)

    total_charges = st.number_input("Total Charges ($)", min_value=0.0,
                                     max_value=15000.0, value=840.0, step=1.0)

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])

    contract_type = st.selectbox("Contract Type",
                                  ["Month-to-Month", "One-Year", "Two-Year"])

    tech_support = st.selectbox("Tech Support", ["No", "Yes"])

    internet_service = st.selectbox("Internet Service",
                                     ["Fiber Optic", "DSL", "None"])

st.divider()

# ── Predict Button ────────────────────────────────────────────────────────────
if st.button("🔮 Predict Churn", use_container_width=True):

    # Step 1 — encode inputs same way as training
    gender_encoded       = 1 if gender == "Female" else 0
    tech_support_encoded = 1 if tech_support == "Yes" else 0
    contract_encoded     = {"Month-to-Month": 0, "One-Year": 1, "Two-Year": 2}[contract_type]

    internet_dsl        = 1 if internet_service == "DSL" else 0
    internet_fiber      = 1 if internet_service == "Fiber Optic" else 0
    internet_none       = 1 if internet_service == "None" else 0

    # Step 2 — build input row in same column order as training
    input_data = pd.DataFrame([{
        'Age':                         age,
        'Gender':                      gender_encoded,
        'Tenure':                      tenure,
        'MonthlyCharges':              monthly_charges,
        'ContractType':                contract_encoded,
        'TotalCharges':                total_charges,
        'TechSupport':                 tech_support_encoded,
        'InternetService_DSL':         internet_dsl,
        'InternetService_Fiber Optic': internet_fiber,
        'InternetService_None':        internet_none
    }])

    # Step 3 — scale and predict
    input_scaled  = scaler.transform(input_data[feature_cols])
    prediction    = model.predict(input_scaled)[0]
    probability   = model.predict_proba(input_scaled)[0][1] * 100

    # Step 4 — show result
    st.subheader("Prediction Result")

    if prediction == 1:
        st.error(f"⚠️ This customer is likely to **Churn**")
    else:
        st.success(f"✅ This customer is likely to **Stay**")

    # Probability bar
    st.markdown(f"**Churn Probability: {probability:.1f}%**")
    st.progress(probability / 100)

    # Risk level
    if probability >= 70:
        risk = "🔴 High Risk"
    elif probability >= 40:
        risk = "🟡 Medium Risk"
    else:
        risk = "🟢 Low Risk"

    st.markdown(f"**Risk Level: {risk}**")

    st.divider()

    # Show what was sent to the model
    with st.expander("See what was sent to the model"):
        st.dataframe(input_data)

else:
    st.info("Fill in the customer details above and click Predict.")

# ── Model Comparison Table ────────────────────────────────────────────────────
st.divider()
st.subheader("Model Comparison")

comparison_df = pd.DataFrame([
    {"Model": k, "F1 Score": v["f1"], "ROC-AUC": v["roc_auc"]}
    for k, v in metadata["results"].items()
])
st.dataframe(comparison_df.set_index("Model"), use_container_width=True)
