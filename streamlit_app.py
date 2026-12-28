import json
from pathlib import Path

import joblib
import streamlit as st

# Project paths
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "tfidf_word_char_lr.joblib"
INFO_PATH = BASE_DIR / "models" / "model_info.json"

# Load model and information
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

with open(INFO_PATH, "r", encoding="utf-8") as file:
    model_info = json.load(file)

# Page settings
st.set_page_config(
    page_title="Roman Urdu Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Roman Urdu Sentiment Analysis")
st.write(
    "Enter a Roman Urdu sentence to predict its sentiment."
)

st.info(
    "This application classifies text into Positive, Negative, or Neutral sentiment."
)

# User input
user_text = st.text_area(
    "Enter Roman Urdu text:",
    placeholder="Example: bohat achi movie thi, mujhe pasand ayi"
)

if st.button("Analyze Sentiment", type="primary"):

    if not user_text.strip():
        st.warning("Please enter some text first.")

    else:
        prediction = model.predict([user_text])[0]
        probabilities = model.predict_proba([user_text])[0]

        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("😊 Positive Sentiment")

        elif prediction == "negative":
            st.error("😞 Negative Sentiment")

        else:
            st.info("😐 Neutral Sentiment")

        st.write("**Confidence Scores:**")

        for label, probability in zip(model.classes_, probabilities):
            st.write(f"{label.capitalize()}: {probability * 100:.2f}%")
            st.progress(float(probability))

# Model information
with st.expander("Model Information"):
    st.write("**Algorithm:** TF-IDF + Logistic Regression")
    st.write("**Training Samples:**", model_info["trained_on_messages"])
    st.write("**Validation Accuracy:**",
             f'{model_info["validation_accuracy"] * 100:.2f}%')
    st.write("**Validation Macro-F1:**",
             model_info["validation_macro_f1"])