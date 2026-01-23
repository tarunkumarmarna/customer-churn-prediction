# Customer Churn Prediction & Analysis System

This repository contains an end-to-end Machine Learning project designed to predict customer churn for a telecommunications company. The project includes a comprehensive data analysis pipeline and a real-time web application for model deployment.

## 🚀 Live Demo

*(Once you deploy to Streamlit Cloud, paste your link here)*
[Link to Streamlit App]

## 📌 Business Problem

Customer churn (the rate at which customers stop doing business with an entity) is a critical metric for service-based industries. It is often more expensive to acquire a new customer than to retain an existing one. This project provides a data-driven solution to identify high-risk customers, allowing the business to implement proactive retention strategies.

## 🛠️ Technical Stack

* **Language:** Python 3.x
* **Data Analysis:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-Learn
* **Deployment:** Streamlit
* **Model Persistence:** Joblib

## 📊 Key Insights from EDA

During the Exploratory Data Analysis (EDA) phase, several critical churn drivers were identified:

* **Tenure:** Customers with lower tenure (months) show a significantly higher probability of churning.
* **Monthly Charges:** High monthly charges are strongly correlated with customer exit.
* **Service Interactions:** Factors such as Internet Service type and Tech Support availability play a vital role in customer satisfaction.

## 🤖 Modeling & Evaluation

I evaluated multiple classification algorithms to find the most robust predictor:

1. **Logistic Regression** (Baseline)
2. **K-Nearest Neighbors (KNN)**
3. **Decision Trees & Random Forests**
4. **Support Vector Machine (SVM)** - *Final Choice*

### Model Performance

The SVM model was optimized using **GridSearchCV** for hyperparameter tuning.

* **Final Accuracy:** 90.5%
* **Preprocessing:** Data was standardized using a `StandardScaler` to ensure feature parity for the SVM algorithm.

## 💻 Web Application

The model is deployed via a **Streamlit** dashboard. Users can input customer details such as Age, Gender, Tenure, and Monthly Charges to receive an instant churn risk assessment.

## 📂 Project Structure

```text
├── Customer_Churn_Analysis.ipynb  # Full data analysis and modeling pipeline
├── churn_app.py                   # Streamlit application code
├── model.pkl                      # Saved SVM model
├── scaler.pkl                     # Saved StandardScaler object
└── requirements.txt               # Project dependencies

```

## ⚙️ Installation & Usage

1. Clone the repository:
```bash
git clone https://github.com/yourusername/customer-churn-prediction.git

```


2. Install dependencies:
```bash
pip install -r requirements.txt

```


3. Run the application:
```bash
streamlit run churn_app.py

```



## 📈 Future Work

* Implement SMOTE (Synthetic Minority Over-sampling Technique) to better handle class imbalance.
* Integrate more advanced boosting algorithms like XGBoost or LightGBM.
* Add a batch-processing feature to the Streamlit app for large CSV uploads.