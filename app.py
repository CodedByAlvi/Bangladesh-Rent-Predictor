
import streamlit as st
import pandas as pd
import joblib
import json

from pathlib import Path

st.set_page_config(
    page_title="BD Rent Predictor",
    page_icon="🏠",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return joblib.load(BASE_DIR / "model.joblib")


model = load_model()

with open(BASE_DIR / "metadata.json") as f:
    metadata = json.load(f)


st.title("🏠 Bangladesh Apartment Rent Predictor")

st.caption(
    "Machine Learning-based monthly rent estimation"
)

locations = [
    loc for loc in metadata["locations"]
    if ", " in loc and "Unknown" not in loc
]

cities = sorted({
    loc.split(", ", 1)[0]
    for loc in locations
})

city = st.selectbox("Select City", cities)

neighbourhoods = sorted([
    loc.split(", ", 1)[1]
    for loc in locations
    if loc.split(", ", 1)[0] == city
])

neighbourhood = st.selectbox(
    "Select Neighbourhood",
    neighbourhoods
)

col1, col2 = st.columns(2)

with col1:
    bedrooms = st.selectbox(
        "Bedrooms",
        metadata["bedrooms"]
    )

with col2:
    bathrooms = st.selectbox(
        "Bathrooms",
        metadata["bathrooms"]
    )

area = st.number_input(
    "Apartment Area (sqft)",
    min_value=metadata["min_area"],
    max_value=metadata["max_area"],
    value=min(
        max(1200, metadata["min_area"]),
        metadata["max_area"]
    ),
    step=50
)

if st.button("Predict Monthly Rent", type="primary"):

    input_data = pd.DataFrame({
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "area_sqft": [area],
        "location_group": [
            f"{city}, {neighbourhood}"
        ]
    })

    prediction = model.predict(input_data)[0]

    st.success("Prediction Completed")

    st.metric(
        "Estimated Monthly Rent",
        f"৳{prediction:,.0f}"
    )

    st.caption(
        "Estimate based on historical apartment listings. "
        "Actual rent may vary."
    )

st.divider()

st.subheader("Model Performance")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Test R²",
    f"{metadata['test_r2']:.4f}"
)

c2.metric(
    "Test MAE",
    f"৳{metadata['test_mae']:,.0f}"
)

c3.metric(
    "Test MAPE",
    f"{metadata['test_mape']:.2f}%"
)

st.caption("Model: " + metadata["model_name"])

st.info(
    "Currently supported cities: Dhaka and Chattogram. "
    "Predictions are limited to locations in the training data."
)
