import streamlit as st
import cv2
import numpy as np
from model.fer_model import EmotionRecognizer

st.set_page_config(page_title="Facial Emotion Recognition", page_icon="😊")

st.title("😄 Facial Emotion Recognition App")
st.write("Upload an image or use your webcam to detect emotions.")

# Initialize model
model = EmotionRecognizer()

# Image upload
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption='Uploaded Image', use_column_width=True)

    # Predict emotion
    top_emotion, emotions = model.predict_emotion(image)

    if top_emotion:
        st.subheader(f"Detected Emotion: {top_emotion.capitalize()}")
        st.json(emotions)
    else:
        st.warning("No face detected. Try another image.")
