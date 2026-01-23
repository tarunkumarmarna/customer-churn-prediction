# Gender -> 1Female , 0 Male
#Churn -> 1 Yes , 0 No
# Scaler is exported as scaler.pkl
# Model is exported as model.pkl
# Order of thhe x -> 'Age', 'Gender', 'Tenure', 'MonthlyCharges'

import streamlit as st
import joblib
import numpy as np

scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Customer Churn Prediction")
st.divider()
st.write("enter value and hit predict button to get prediction")
st.divider()

age = st.number_input("Enter Age", min_value=18, max_value=100, value=30, step=1)
tenure = st.number_input("Enter Tenure (in months)", min_value=0, max_value=142, value=12, step=1)
gender = st.selectbox("Select Gender", options=["Male", "Female"])
MonthlyCharges = st.number_input("Enter Monthly Charges", min_value=0.0, max_value=1000.0, value=70.0, step=0.1)

st.divider()

predictbutton = st.button("Predict")

if predictbutton:
    gender_selected = 1 if gender == "Female" else 0
    x = [age ,gender_selected ,tenure ,MonthlyCharges]
    x1 = np.array(x)
    x_array = scaler.transform([x1])
    prediction = model.predict(x_array)[0]
    predicted = "Yes" if prediction == 1 else "No"
    st.write(f"The predicted result is : {predicted}")




else:
    st.write("please enter all values and click predict button")
