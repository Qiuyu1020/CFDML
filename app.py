import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

# Load model and scaler
model = joblib.load(r"D:\DESKTOP\CFD_ML\xgboost_model.pkl")
# scaler = joblib.load(r"D:\DESKTOP\CFD_ML\XGBoostplot\scaler.pkl")


input_features = [
    'CCA_Length', 'CCA_DiameterStart', 'CCA_WidenStartRatio',
    'CCA_AnglePlanarity', 'CCA_AngleYaw', 'CCA_CurvePlanarity', 'CCA_CurveYaw',
    'BIF_DiameterStart', 'BIF_DistanceFactor', 'BIF_Length', 'BIF_MaxDiameter',
    'ICA_Length', 'ICA_ShiftBIF', 'ICA_DiameterStart', 'ICA_DiameterEnd',
    'ICA_AngleCentre', 'ICA_AnglePlanarity', 'ICA_CurvePlanarity', 'ICA_CurveYaw',
    'ECA_Length', 'ECA_ShiftBIF', 'ECA_DiameterStart', 'ECA_DiameterEnd',
    'ECA_AngleCentre', 'ECA_AnglePlanarity', 'ECA_CurvePlanarity', 'ECA_CurveYaw'
]


st.title("Stroke Probability Estimator")
st.markdown("Input carotid artery geometric features to estimate the stroke risk.")

user_input = []
with st.form("geometry_form"):
    for feature in input_features:
        value = st.number_input(feature, value=0.0, format="%.4f")
        user_input.append(value)
    submitted = st.form_submit_button("Predict Stroke Probability")

if submitted:
    input_df = pd.DataFrame([user_input], columns=input_features)
    input_scaled = input_df
    stroke_prob = model.predict_proba(input_scaled)[0,1]

    st.success(f"Predicted stroke probability: **{stroke_prob:.4f}**")

    if stroke_prob > 0.7:
        st.warning(" High risk — Immediate evaluation advised.")
    elif stroke_prob > 0.4:
        st.info(" Moderate risk — Consider medical attention.")
    else:
        st.info("Low risk — Keep monitoring.")

