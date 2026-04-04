import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from src.pipeline import ChurnPipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Churn Prediction",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Load artifacts ─────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

@st.cache_resource
def load_pipeline():
    return ChurnPipeline(model_dir=MODEL_DIR)

@st.cache_data
def load_metadata():
    with open(os.path.join(MODEL_DIR, 'metadata.json')) as f:
        return json.load(f)

@st.cache_data
def load_shap():
    path = os.path.join(MODEL_DIR, 'shap_importance.csv')
    return pd.read_csv(path, index_col=0)

@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), '..', 'customer_churn_data.csv')
    return pd.read_csv(data_path)

pipeline = load_pipeline()
meta     = load_metadata()

# ── Sidebar nav ────────────────────────────────────────────────────────────────
st.sidebar.title("📉 Churn Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "🔍 Single Prediction", "📂 Batch Prediction",
     "📊 SHAP Explainability", "🤖 Model Info"]
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Model: **{meta['best_model']}**")
st.sidebar.caption(f"ROC-AUC: **{meta['results'][meta['best_model']]['roc_auc']}**")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("Customer Churn Prediction System")
    st.markdown("""
    This application uses a Machine Learning model trained on **1,000 telecom customers**
    to predict the likelihood of customer churn. It helps retention teams identify
    high-risk customers before they leave.
    """)

    col1, col2, col3, col4 = st.columns(4)
    best = meta['best_model']
    col1.metric("Best Model",  best.split()[0])
    col2.metric("ROC-AUC",    meta['results'][best]['roc_auc'])
    col3.metric("F1 Score",   meta['results'][best]['f1'])
    col4.metric("Features Used", "9")

    st.markdown("---")
    st.subheader("Model Comparison")

    perf = pd.DataFrame([
        {'Model': k, 'F1 Score': v['f1'], 'ROC-AUC': v['roc_auc']}
        for k, v in meta['results'].items()
    ])

    fig = go.Figure()
    fig.add_trace(go.Bar(name='F1 Score', x=perf['Model'], y=perf['F1 Score'],
                         marker_color='#3498DB'))
    fig.add_trace(go.Bar(name='ROC-AUC',  x=perf['Model'], y=perf['ROC-AUC'],
                         marker_color='#E74C3C'))
    fig.update_layout(barmode='group', yaxis=dict(range=[0.85, 1.02]),
                      height=350, title="F1 & ROC-AUC by Model")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Dataset Overview")
    df = load_data()
    col1, col2 = st.columns(2)
    with col1:
        churn_counts = df['Churn'].value_counts()
        fig2 = px.pie(values=churn_counts.values, names=churn_counts.index,
                      title='Churn Distribution', color_discrete_sequence=['#E74C3C','#2ECC71'])
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        fig3 = px.histogram(df, x='Tenure', color='Churn', nbins=30,
                            title='Tenure Distribution by Churn',
                            color_discrete_sequence=['#2ECC71','#E74C3C'])
        st.plotly_chart(fig3, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — SINGLE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Single Prediction":
    st.title("Single Customer Prediction")
    st.markdown("Enter customer details to get an instant churn risk assessment.")

    col1, col2 = st.columns(2)

    with col1:
        age             = st.slider("Age", 18, 90, 35)
        gender          = st.selectbox("Gender", ["Male", "Female"])
        tenure          = st.slider("Tenure (months)", 0, 130, 12)
        monthly_charges = st.number_input("Monthly Charges ($)", 10.0, 200.0, 70.0, 0.5)

    with col2:
        total_charges   = st.number_input("Total Charges ($)", 0.0, 15000.0,
                                           float(monthly_charges * tenure), 1.0)
        contract_type   = st.selectbox("Contract Type",
                                       ["Month-to-Month", "One-Year", "Two-Year"])
        tech_support    = st.selectbox("Tech Support", ["Yes", "No"])
        internet_service = st.selectbox("Internet Service",
                                        ["Fiber Optic", "DSL", "None"])

    st.markdown("---")

    if st.button("🔮 Predict Churn", use_container_width=True):
        result = pipeline.predict_single(
            age=age, gender=gender, tenure=tenure,
            monthly_charges=monthly_charges,
            contract_type=contract_type,
            total_charges=total_charges,
            tech_support=tech_support,
            internet_service=internet_service
        )

        c1, c2, c3 = st.columns(3)
        pred  = result['prediction']
        prob  = result['probability']
        risk  = result['risk_level']

        color = "#E74C3C" if pred == "Yes" else "#2ECC71"
        c1.markdown(f"""
        <div style='background:{color};padding:20px;border-radius:10px;text-align:center;color:white'>
        <h2>{'⚠️ Will Churn' if pred=='Yes' else '✅ Will Stay'}</h2>
        </div>""", unsafe_allow_html=True)

        c2.metric("Churn Probability", f"{prob:.1f}%")
        c3.metric("Risk Level", str(risk))

        st.markdown("---")
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob,
            title={'text': "Churn Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar':  {'color': color},
                'steps': [
                    {'range': [0,  40],  'color': '#D5F5E3'},
                    {'range': [40, 70],  'color': '#FCF3CF'},
                    {'range': [70, 100], 'color': '#FADBD8'}
                ]
            }
        ))
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — BATCH PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📂 Batch Prediction":
    st.title("Batch Prediction")
    st.markdown("Upload a CSV file with customer data to predict churn for multiple customers at once.")

    st.info("**Required columns:** Age, Gender, Tenure, MonthlyCharges, ContractType, "
            "TotalCharges, TechSupport, InternetService")

    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_upload = pd.read_csv(uploaded)
        st.subheader("Uploaded Data Preview")
        st.dataframe(df_upload.head(10))

        with st.spinner("Running predictions..."):
            try:
                results_df = pipeline.predict(df_upload)
                st.success(f"Predictions complete for {len(results_df)} customers.")

                c1, c2, c3 = st.columns(3)
                churn_count = (results_df['Churn_Prediction'] == 'Yes').sum()
                c1.metric("Total Customers", len(results_df))
                c2.metric("Predicted Churn", churn_count)
                c3.metric("Churn Rate", f"{churn_count/len(results_df):.1%}")

                risk_counts = results_df['Risk_Level'].value_counts()
                fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                             title='Risk Level Distribution',
                             color_discrete_sequence=['#2ECC71','#F39C12','#E74C3C'])
                st.plotly_chart(fig, use_container_width=True)

                st.subheader("Results Table")
                st.dataframe(results_df[['Churn_Prediction', 'Churn_Probability',
                                         'Risk_Level']].join(df_upload), height=400)

                csv = results_df.to_csv(index=False).encode('utf-8')
                st.download_button("⬇️ Download Results CSV", csv,
                                   "churn_predictions.csv", "text/csv",
                                   use_container_width=True)
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.caption("No file uploaded yet. You can test with the original dataset.")
        if st.button("Use sample data"):
            df = load_data().drop(columns=['Churn'], errors='ignore')
            st.dataframe(df.head())


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 SHAP Explainability":
    st.title("SHAP Feature Importance")
    st.markdown("""
    **SHAP (SHapley Additive exPlanations)** shows how much each feature contributes
    to the model's predictions. Higher values = more impact on churn prediction.
    """)

    try:
        shap_df = load_shap().reset_index()
        shap_df.columns = ['Feature', 'Importance']
        shap_df = shap_df.sort_values('Importance', ascending=True)

        fig = px.bar(shap_df, x='Importance', y='Feature', orientation='h',
                     title='Mean |SHAP Value| per Feature',
                     color='Importance', color_continuous_scale='RdYlGn_r',
                     height=500)
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("Top Churn Drivers — Business Interpretation")

        top = shap_df.sort_values('Importance', ascending=False).head(3)['Feature'].tolist()
        interpretations = {
            'ContractType':           '📄 Month-to-month customers are significantly more likely to churn than long-term contract holders.',
            'TechSupport':            '🛠️ Customers without tech support churn more — they face unresolved issues.',
            'Tenure':                 '📅 Low-tenure customers haven\'t built loyalty yet — high early churn risk.',
            'MonthlyCharges':         '💵 Higher monthly bills increase price sensitivity and churn likelihood.',
            'TotalCharges':           '💰 Lower total charges = shorter relationship = higher risk.',
            'InternetService_DSL':    '🌐 DSL customers show different churn patterns vs Fiber Optic.',
            'InternetService_Fiber Optic': '🌐 Fiber Optic customers may have higher expectations and churn faster if unmet.',
            'InternetService_None':   '📡 No internet service customers have distinct retention needs.',
            'Gender':                 '👤 Gender shows minimal impact on churn in this dataset.',
            'Age':                    '🧑 Age has moderate influence on churn behaviour.'
        }

        for feat in top:
            st.info(interpretations.get(feat, f"**{feat}** is a key churn driver."))

    except FileNotFoundError:
        st.warning("SHAP data not found. Run the modeling notebook first.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — MODEL INFO
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Info":
    st.title("Model Information")

    st.subheader("Training Setup")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Data**
        - Dataset: 1,000 telecom customers
        - Features: 9 (after preprocessing)
        - Train/Test split: 80/20 (stratified)
        - Class imbalance fix: SMOTE

        **Models Evaluated**
        - Logistic Regression (baseline)
        - Random Forest
        - XGBoost
        """)
    with col2:
        st.markdown(f"""
        **Best Model: {meta['best_model']}**
        - F1 Score: {meta['results'][meta['best_model']]['f1']}
        - ROC-AUC:  {meta['results'][meta['best_model']]['roc_auc']}

        **Evaluation Metrics**
        - Primary: ROC-AUC (handles imbalance)
        - Secondary: F1 Score
        - NOT accuracy (misleading with imbalanced data)
        """)

    st.markdown("---")
    st.subheader("All Model Results")
    perf_df = pd.DataFrame([
        {'Model': k, 'F1 Score': v['f1'], 'ROC-AUC': v['roc_auc']}
        for k, v in meta['results'].items()
    ])
    st.dataframe(perf_df.set_index('Model'), use_container_width=True)

    st.markdown("---")
    st.subheader("Feature List")
    feat_df = pd.DataFrame({'Feature': meta['features'],
                             'Index': range(len(meta['features']))})
    st.dataframe(feat_df.set_index('Index'), use_container_width=True)

    st.markdown("---")
    st.subheader("Tech Stack")
    st.markdown("""
    | Component | Technology |
    |---|---|
    | Language | Python 3.11 |
    | ML | scikit-learn, XGBoost |
    | Imbalance | imbalanced-learn (SMOTE) |
    | Explainability | SHAP |
    | App | Streamlit |
    | Visualisation | Plotly |
    | Deployment | Streamlit Cloud + Docker |
    | CI/CD | GitHub Actions |
    """)
