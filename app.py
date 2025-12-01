import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, RTCConfiguration
import cv2
import numpy as np
from tensorflow.keras.models import load_model

# Load your trained Keras model
model = load_model("D:/Python/yolov8/SpeakHands/enough/signlanguagedetectionmodel.h5")

# Define the class labels
labels = ['Hello', 'ILoveYou', 'No', 'Yes'] # ← update with your actual labels

st.title("Sign Language Caption Generator")

# WebRTC config (needed for webcam to work in browser)
rtc_config = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})


# Process video frames
class VideoProcessor(VideoProcessorBase):
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        h, w, _ = img.shape

        # Preprocess image
        resized = cv2.resize(img, (64, 64))  # match your model's input
        normalized = resized / 255.0
        input_data = np.expand_dims(normalized, axis=0)

        # Predict
        prediction = model.predict(input_data)
        pred_label = labels[np.argmax(prediction)]

        # Add text on frame
        cv2.putText(img, f"Prediction: {pred_label}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        return img


# Stream video and apply model
webrtc_streamer(key="sign-detection",
                video_processor_factory=VideoProcessor,
                rtc_configuration=rtc_config)
#include <iostream>using namespace std;
