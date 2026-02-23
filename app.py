import streamlit as st
import pandas as pd
import joblib

# ----------------------------
# Load models and training columns
# ----------------------------
reg_model = joblib.load("regression_model.pkl")
rf_model = joblib.load("classification_model.pkl")
model_columns = joblib.load("model_columns.pkl")

data = pd.read_csv("final_dataset.csv")

st.title("🌍 Tourism Experience Analytics")

st.header("Enter Your Details")

# ----------------------------
# User Inputs
# ----------------------------
visit_year = st.number_input("Visit Year", 2000, 2025, 2023)
visit_month = st.number_input("Visit Month", 1, 12, 6)

selected_country = st.selectbox("Country", sorted(data["Country"].dropna().unique()))
selected_city = st.selectbox("City", sorted(data["CityName"].dropna().unique()))
selected_attraction_type = st.selectbox("Attraction Type", sorted(data["AttractionType"].dropna().unique()))
selected_region = st.selectbox("Region", sorted(data["Region"].dropna().unique()))
selected_continent = st.selectbox("Continent", sorted(data["Continent"].dropna().unique()))

# ----------------------------
# Create Raw Input (NO MANUAL DUMMIES)
# ----------------------------
input_raw = pd.DataFrame({
    "VisitYear": [visit_year],
    "VisitMonth": [visit_month],
    "Country": [selected_country],
    "CityName": [selected_city],
    "AttractionType": [selected_attraction_type],
    "Region": [selected_region],
    "Continent": [selected_continent]
})

# ----------------------------
# Apply SAME encoding as training
# ----------------------------
input_encoded = pd.get_dummies(input_raw)

# Add missing columns (that were present during training)
input_encoded = input_encoded.reindex(columns=model_columns, fill_value=0)

# ----------------------------
# Predict Rating
# ----------------------------
if st.button("Predict Rating"):
    rating_pred = reg_model.predict(input_encoded)[0]
    st.success(f"⭐ Predicted Rating: {round(rating_pred, 2)}")

# ----------------------------
# Predict Visit Mode
# ----------------------------
if st.button("Predict Visit Mode"):
    mode_pred = rf_model.predict(input_encoded)[0]
    st.success(f"✈️ Predicted Visit Mode: {mode_pred}")

# ----------------------------
# Recommendation Section
# ----------------------------
st.header("🔥 Top Recommended Attractions")

top_attractions = (
    data.groupby("Attraction")["Rating"]
    .mean()
    .sort_values(ascending=False)
    .head(5)
)

st.table(top_attractions)