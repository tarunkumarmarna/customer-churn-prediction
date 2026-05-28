import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import shap
import matplotlib.pyplot as plt
import warnings
from pathlib import Path
warnings.filterwarnings('ignore')

BASE = Path(__file__).parent  # makes paths work from any directory

@st.cache_resource
def load_model():
    pipeline = joblib.load(BASE / 'models' / 'model.pkl')
    with open(BASE / 'models' / 'metadata.json') as f:
        metadata = json.load(f)
    return pipeline, metadata

@st.cache_resource
def load_explainer(_pipeline):
    # building the explainer takes a second, so cache it
    classifier = _pipeline.named_steps['classifier']
    return shap.TreeExplainer(classifier)

pipeline, metadata = load_model()
explainer = load_explainer(pipeline)

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="centered")
st.title("📉 Customer Churn Prediction")
st.markdown("predict whether a customer is likely to churn based on their account details.")
st.divider()

# sidebar
best = metadata['best_model']
st.sidebar.title("Model Info")
st.sidebar.markdown(f"**Model:** {best}")
st.sidebar.markdown(f"**ROC-AUC:** {metadata['results'][best]['roc_auc']}")
st.sidebar.markdown(f"**F1 Score:** {metadata['results'][best]['f1']}")
st.sidebar.divider()
st.sidebar.markdown("**Top Churn Drivers**")
st.sidebar.markdown("1. Contract Type")
st.sidebar.markdown("2. Tech Support")
st.sidebar.markdown("3. Tenure")

st.subheader("Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=18, max_value=90, value=35)
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=130, value=12)
    monthly_charges = st.number_input("Monthly Charges ($)", min_value=10.0, max_value=200.0, value=70.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", min_value=0.0, max_value=15000.0, value=840.0, step=1.0)

with col2:
    gender = st.selectbox("Gender", ["Male", "Female"])
    contract_type = st.selectbox("Contract Type", ["Month-to-Month", "One-Year", "Two-Year"])
    tech_support = st.selectbox("Tech Support", ["No", "Yes"])
    internet_service = st.selectbox("Internet Service", ["Fiber Optic", "DSL", "None"])

st.divider()

if st.button("🔮 Predict Churn", use_container_width=True):

    input_df = pd.DataFrame([{
        'Age': age, 'Gender': gender, 'Tenure': tenure,
        'MonthlyCharges': monthly_charges, 'ContractType': contract_type,
        'TotalCharges': total_charges, 'TechSupport': tech_support,
        'InternetService': internet_service
    }])

    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1] * 100

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ This customer is likely to **Churn**")
    else:
        st.success("✅ This customer is likely to **Stay**")

    st.markdown(f"**Churn Probability: {probability:.1f}%**")
    st.progress(probability / 100)

    if probability >= 70:
        risk = "🔴 High Risk"
    elif probability >= 40:
        risk = "🟡 Medium Risk"
    else:
        risk = "🟢 Low Risk"

    st.markdown(f"**Risk Level: {risk}**")
    st.divider()

    # what should the business do about this customer
    st.subheader("Recommended Action")
    if probability >= 70:
        st.error("**High Priority** — reach out within 48 hours.")
        st.markdown("- offer contract upgrade with a discount")
        st.markdown("- enroll in free tech support trial")
        st.markdown("- pass to retention team if tenure > 24 months")
    elif probability >= 40:
        st.warning("**Keep an eye on this one** — follow up next month.")
        st.markdown("- send a satisfaction survey")
        st.markdown("- offer loyalty discount on next bill")
    else:
        st.success("**No action needed** — low churn risk.")
        st.markdown("- good candidate for upsell if tenure > 12 months")
    st.divider()

    # shap waterfall — why did the model give this prediction
    st.subheader("Why this prediction?")
    st.markdown("shows which features pushed this customer toward churn or away from it.")

    try:
        fitted_preprocessor = pipeline.named_steps['preprocessor']
        input_transformed = fitted_preprocessor.transform(input_df)

        NUMERIC = ['Age', 'Tenure', 'MonthlyCharges', 'TotalCharges']
        BINARY  = ['Gender', 'TechSupport']
        ORDINAL = ['ContractType']
        NOMINAL = ['InternetService']

        bin_names = list(fitted_preprocessor.named_transformers_['bin'].get_feature_names_out(BINARY))
        nom_names = list(fitted_preprocessor.named_transformers_['nom'].get_feature_names_out(NOMINAL))
        feature_names = NUMERIC + bin_names + ORDINAL + nom_names

        shap_vals = explainer.shap_values(input_transformed)

        shap_exp = shap.Explanation(
            values=shap_vals[0],
            base_values=explainer.expected_value,
            data=input_transformed[0],
            feature_names=feature_names
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        shap.plots.waterfall(shap_exp, show=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    except Exception as e:
        st.warning(f"shap plot unavailable: {e}")

    st.divider()

    with st.expander("see raw input sent to model"):
        st.dataframe(input_df)

else:
    st.info("fill in the customer details above and click predict.")

st.divider()
st.subheader("Model Comparison")

comparison_df = pd.DataFrame([
    {"Model": k, "F1 Score": v["f1"], "ROC-AUC": v["roc_auc"]}
    for k, v in metadata["results"].items()
])
st.dataframe(comparison_df.set_index("Model"), use_container_width=True)
