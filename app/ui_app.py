# 1. Import libraries
import streamlit as st
import joblib
import numpy as np

# 2. Load model and vectorizer
model = joblib.load('D:\\emotion_fusion_analyzer\\models\\sentiment_model.pkl')
vectorizer = joblib.load('D:\\emotion_fusion_analyzer\\models\\vectorizer.pkl')

# 3. App title and description
st.set_page_config(page_title="Sentiment Analyzer", layout="centered")
st.title("📝 Emotion from Text")
st.write("Enter a review or sentence to detect sentiment using ML.")

# 4. Text input box
user_input = st.text_area("Type your message here...", height=150)

# 5. Predict on button click
if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        # Clean and vectorize the input
        cleaned_input = user_input.lower()
        vectorized_input = vectorizer.transform([cleaned_input])

        # Predict
        prediction = model.predict(vectorized_input)[0]
        prob = model.predict_proba(vectorized_input).max()

        # Display result
        if prediction == 1:
            st.success(f"🟢 Positive Sentiment (Confidence: {prob:.2f})")
        else:
            st.error(f"🔴 Negative Sentiment (Confidence: {prob:.2f})")
