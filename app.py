import streamlit as st
import pandas as pd
from sklearn.linear_model import LogisticRegression

st.title("Customer Churn Prediction App")

st.write("Enter customer details:")

tenure = st.slider("Tenure (months)", 0, 72, 12)
monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
total = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

if st.button("Predict"):
    # Placeholder logic
    if tenure < 12 and monthly > 80:
        st.error("High Risk of Churn")
    else:
        st.success("Low Risk of Churn")
