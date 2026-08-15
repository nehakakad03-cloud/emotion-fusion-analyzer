import streamlit as st
import joblib
import cv2
import numpy as np
import time
from keras.models import load_model
from keras.preprocessing.image import img_to_array

# Page Setup
st.set_page_config(page_title="Emotion Fusion Analyzer", layout="centered")
st.title("🧠 Emotion Fusion Analyzer")

# Tabs
tab1, tab2 = st.tabs(["📝 Text Sentiment", "📷 Face Emotion"])

# -----------------------
# TAB 1 - TEXT LOGIC
# -----------------------
with tab1:
    st.header("Text-Based Sentiment Analysis")

    # Load model + vectorizer
    model = joblib.load('D:\\emotion_fusion_analyzer\\models\\sentiment_model.pkl')
    vectorizer = joblib.load('D:\\emotion_fusion_analyzer\\models\\vectorizer.pkl')

    user_input = st.text_area("Type your message here...", height=150)

    if st.button("Analyze"):
        if user_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            cleaned_input = user_input.lower()
            vectorized_input = vectorizer.transform([cleaned_input])
            prediction = model.predict(vectorized_input)[0]
            prob = model.predict_proba(vectorized_input).max()

            if prediction == 1:
                st.success(f"🟢 Positive Sentiment (Confidence: {prob:.2f})")
            else:
                st.error(f"🔴 Negative Sentiment (Confidence: {prob:.2f})")

# -----------------------
# TAB 2 - FACE LOGIC
# -----------------------
with tab2:
    st.header("Real-Time Facial Emotion Detection")

    # Load model (once per session)
    if 'face_model' not in st.session_state:
        st.session_state.face_model = load_model("D:\\emotion_fusion_analyzer\\app\\emotion_model_custom.h5")

    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    if 'run' not in st.session_state:
        st.session_state.run = False

    col1, col2 = st.columns(2)
    with col1:
        if st.button("📷 Start Webcam"):
            st.session_state.run = True
    with col2:
        if st.button("❌ Stop Webcam"):
            st.session_state.run = False

    FRAME_WINDOW = st.image([])

    if st.session_state.run:
        cap = cv2.VideoCapture(0)
        st.success("Webcam running...")

        while st.session_state.run:
            ret, frame = cap.read()
            if not ret:
                st.warning("⚠️ Unable to access webcam.")
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_classifier.detectMultiScale(gray, 1.3, 5)

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_gray = cv2.resize(roi_gray, (48, 48))
                roi = roi_gray.astype("float") / 255.0
                roi = img_to_array(roi)
                roi = np.expand_dims(roi, axis=0)

                prediction = st.session_state.face_model.predict(roi, verbose=0)[0]
                label = emotion_labels[np.argmax(prediction)]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            time.sleep(0.05)

            if not st.session_state.run:
                break

        cap.release()
        FRAME_WINDOW.image([])
    else:
        st.info("Click 'Start Webcam' to begin.")
