import streamlit as st
import cv2
import numpy as np
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import time

# Load model once safely (only if not loaded yet)
if 'model' not in st.session_state:
    st.session_state.model = load_model("emotion_model_custom.h5")

# Emotion classes
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Streamlit UI
st.set_page_config(page_title="Real-Time Emotion Detector", layout="centered")
st.title("🎥 Real-Time Emotion Detection")
st.markdown("Detect facial emotions from webcam using a trained CNN model.")

# Webcam state setup
if 'run' not in st.session_state:
    st.session_state.run = False

# Buttons: Separate Start and Stop
col1, col2 = st.columns(2)
with col1:
    if st.button("📷 Start Webcam"):
        st.session_state.run = True
with col2:
    if st.button("❌ Stop Webcam"):
        st.session_state.run = False

FRAME_WINDOW = st.image([])

# If webcam is running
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

            prediction = st.session_state.model.predict(roi, verbose=0)[0]
            label = emotion_labels[np.argmax(prediction)]

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        time.sleep(0.05)

        # Allow Streamlit to catch state updates
        if not st.session_state.run:
            break

    cap.release()
    FRAME_WINDOW.image([])

else:
    st.info("Click 'Start Webcam' to begin.")
