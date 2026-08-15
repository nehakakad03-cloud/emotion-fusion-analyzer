# Real-Time Facial Emotion Detection (Sentiment Analysis)

A Convolutional Neural Network (CNN)–based system that detects and classifies facial emotions in real time via webcam — enabling more natural, emotion-aware human-computer interaction.

## Overview

This project uses a CNN trained on facial expression data to classify emotions (e.g. happy, sad, angry, neutral, surprised) from live webcam video. OpenCV handles face detection and video capture, the trained Keras/TensorFlow model performs the emotion classification, and results are displayed through an interactive Streamlit interface in real time.

## Features

- Real-time facial emotion detection via live webcam feed
- CNN-based classification across multiple emotion categories
- Face detection and frame preprocessing using OpenCV
- Interactive Streamlit UI for live visualization of predictions
- Stores image metadata (e.g. timestamps, predicted emotion) in SQLite for later analysis

## Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow, Keras (CNN)
- **Computer Vision:** OpenCV
- **App/UI:** Streamlit
- **Data Handling:** NumPy, Matplotlib
- **Database:** SQLite (image metadata storage)

## How It Works

1. OpenCV captures live video from the webcam and detects faces frame-by-frame
2. Detected face regions are cropped, preprocessed, and resized to match the CNN's input format
3. The trained Keras/TensorFlow CNN model predicts the emotion class for each detected face
4. Predictions are displayed live in the Streamlit interface, overlaid on the video feed
5. Metadata for each detection (timestamp, predicted emotion) is logged to SQLite

``

