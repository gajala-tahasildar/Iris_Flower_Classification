
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Load saved model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "iris_model.pkl")

# Page configuration
st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="centered"
)

# Title
st.title("🌸 Iris Flower Classification")

st.write(
    "Predict the species of an Iris flower "
    "using Machine Learning."
)

st.divider()

st.subheader("Enter Flower Measurements")

# User inputs
sepal_length = st.slider(
    "Sepal Length (cm)", 4.0, 8.0, 5.1, 0.1
)

sepal_width = st.slider(
    "Sepal Width (cm)", 2.0, 5.0, 3.5, 0.1
)

petal_length = st.slider(
    "Petal Length (cm)", 1.0, 7.0, 1.4, 0.1
)

petal_width = st.slider(
    "Petal Width (cm)", 0.1, 2.5, 0.2, 0.1
)

# Input DataFrame
input_data = pd.DataFrame([[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]], columns=[
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)"
])

st.divider()

# Prediction button
if st.button("Predict Iris Species", type="primary"):

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    st.success(f"Predicted Species: {prediction.title()}")

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Species": model.classes_,
        "Probability": probabilities
    })

    probability_df["Probability"] *= 100

    st.bar_chart(
        probability_df.set_index("Species")
    )

    st.dataframe(
        probability_df.style.format({
            "Probability": "{:.2f}%"
        }),
        use_container_width=True
    )

st.divider()

st.caption("Developed using Python, Scikit-learn and Streamlit.")
