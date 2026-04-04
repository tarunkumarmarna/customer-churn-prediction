import pandas as pd
import numpy as np
import joblib
import os

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')


class ChurnPipeline:
    """Reusable inference pipeline for customer churn prediction."""

    def __init__(self, model_dir: str = MODEL_DIR):
        self.model_dir    = model_dir
        self.model        = joblib.load(os.path.join(model_dir, 'model.pkl'))
        self.scaler       = joblib.load(os.path.join(model_dir, 'scaler.pkl'))
        self.feature_cols = joblib.load(os.path.join(model_dir, 'feature_cols.pkl'))

    def _preprocess(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()

        if 'CustomerID' in df.columns:
            df.drop(columns=['CustomerID'], inplace=True)

        if 'InternetService' in df.columns:
            df['InternetService'] = df['InternetService'].fillna('None')
        else:
            df['InternetService'] = 'None'

        # Use is_numeric_dtype — works across all pandas versions
        if not pd.api.types.is_numeric_dtype(df['Gender']):
            df['Gender'] = (df['Gender'] == 'Female').astype(int)

        if not pd.api.types.is_numeric_dtype(df['TechSupport']):
            df['TechSupport'] = (df['TechSupport'] == 'Yes').astype(int)

        if not pd.api.types.is_numeric_dtype(df['ContractType']):
            df['ContractType'] = df['ContractType'].map(
                {'Month-to-Month': 0, 'One-Year': 1, 'Two-Year': 2}
            )

        df = pd.get_dummies(df, columns=['InternetService'], drop_first=False)

        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0

        X = df[self.feature_cols].astype(float)
        return self.scaler.transform(X)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X     = self._preprocess(df)
        preds = self.model.predict(X)
        probs = self.model.predict_proba(X)[:, 1]
        result = df.copy()
        result['Churn_Prediction']  = np.where(preds == 1, 'Yes', 'No')
        result['Churn_Probability'] = np.round(probs * 100, 2)
        result['Risk_Level']        = pd.cut(
            probs, bins=[0, 0.4, 0.7, 1.0],
            labels=['Low', 'Medium', 'High']
        )
        return result

    def predict_single(self, age, gender, tenure, monthly_charges,
                       contract_type, total_charges, tech_support,
                       internet_service) -> dict:
        row = pd.DataFrame([{
            'Age':             age,
            'Gender':          gender,
            'Tenure':          tenure,
            'MonthlyCharges':  monthly_charges,
            'ContractType':    contract_type,
            'TotalCharges':    total_charges,
            'TechSupport':     tech_support,
            'InternetService': internet_service
        }])
        result = self.predict(row)
        return {
            'prediction':  result['Churn_Prediction'].iloc[0],
            'probability': float(result['Churn_Probability'].iloc[0]),
            'risk_level':  str(result['Risk_Level'].iloc[0])
        }
