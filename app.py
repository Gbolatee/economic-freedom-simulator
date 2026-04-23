import streamlit as st
import pandas as pd
import joblib
import statsmodels.api as sm

# ---------------------------
# LOAD MODEL
# ---------------------------
bundle = joblib.load("models/model2.pkl")
model = bundle["model"]

# ---------------------------
# APP TITLE
# ---------------------------
st.title("Economic Freedom Policy Simulator")

st.write("""
Adjust the policy variables below to simulate how they affect
a country's economic freedom score.
""")

# ---------------------------
# USER INPUTS (SLIDERS)
# ---------------------------
property_rights = st.slider("Property Rights", 0, 100, 60)
financial_freedom = st.slider("Financial Freedom", 0, 100, 60)
fiscal_health = st.slider("Fiscal Health", 0, 100, 60)
government_spending = st.slider("Government Spending", 0, 100, 60)

# ---------------------------
# CREATE INPUT DATA
# ---------------------------
input_df = pd.DataFrame([{
    "Property_Rights": property_rights,
    "Financial_Freedom": financial_freedom,
    "Fiscal_Health": fiscal_health,
    "Government_Spending": government_spending
}])

# Add intercept
input_df = sm.add_constant(input_df, has_constant="add")

# ---------------------------
# MAKE PREDICTION (SIMULATION)
# ---------------------------
prediction = model.predict(input_df).iloc[0]

# ---------------------------
# DISPLAY RESULT
# ---------------------------
st.metric("Simulated Economic Freedom Score", round(prediction, 2))

# ---------------------------
# SIMPLE INTERPRETATION
# ---------------------------
st.write("""
Higher values of Property Rights and Financial Freedom typically
increase the economic freedom score the most based on this model.
""")