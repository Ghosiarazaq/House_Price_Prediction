import streamlit as st
import pandas as pd
import joblib

# ---------------------------
# Load Model
# ---------------------------
model = joblib.load("house_price_model.pkl")

# ---------------------------
# Page Configuration
# ---------------------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="centered"
)

# ---------------------------
# Title & Description
# ---------------------------
st.title("🏠 House Price Prediction App")
st.write("Predict house prices using a trained Machine Learning model")

st.markdown("---")

# ---------------------------
# User Inputs
# ---------------------------
property_type = st.selectbox("Property Type", ["House", "Flat", "Upper Portion", "Lower Portion"])

location = st.text_input("Location (e.g. DHA Phase 5, Gulberg, G-10)", "DHA Defence")

city = st.selectbox("City", ["Karachi", "Lahore", "Islamabad", "Rawalpindi", "Faisalabad"])
province_name = st.selectbox("Province", ["Punjab", "Sindh", "Islamabad"])

latitude = st.number_input("Latitude", value=33.6844)
longitude = st.number_input("Longitude", value=73.0479)

baths = st.number_input("Bathrooms", min_value=1, max_value=10, value=2)
purpose = st.selectbox("Purpose", ["For Sale", "For Rent"])
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)

area_type = st.selectbox("Area Type", ["Marla", "Kanal"])
area_size = st.number_input("Area Size", min_value=1.0, value=5.0)
area_category = st.selectbox("Area Category", ["0-5 Marla", "5-10 Marla", "10-20 Marla", "1 Kanal"])

# ---------------------------
# Create Input DataFrame
# EXACT training order (price removed)
# ---------------------------
FEATURE_COLUMNS = [
    "property_type",
    "location",
    "city",
    "province_name",
    "latitude",
    "longitude",
    "baths",
    "purpose",
    "bedrooms",
    "area_type",
    "area_size",
    "area_category"
]

input_data = pd.DataFrame([{
    "property_type": property_type,
    "location": location,
    "city": city,
    "province_name": province_name,
    "latitude": latitude,
    "longitude": longitude,
    "baths": baths,
    "purpose": purpose,
    "bedrooms": bedrooms,
    "area_type": area_type,
    "area_size": area_size,
    "area_category": area_category
}])

input_data = input_data[FEATURE_COLUMNS]

# ---------------------------
# Prediction
# ---------------------------
if st.button("Predict Price"):
    prediction = model.predict(input_data)
    st.success(f"Estimated House Price: PKR {int(prediction[0]):,}")
