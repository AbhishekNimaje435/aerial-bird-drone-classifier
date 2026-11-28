import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

import config as C


@st.cache_resource
def load_model(name):
    return keras.models.load_model(C.MODELS_DIR / f"{name}.keras")


st.set_page_config(page_title="Bird vs Drone Classifier", page_icon="🛸")
st.title("Bird vs Drone Classifier")
st.write("Upload an aerial image and the model will predict whether it shows a bird or a drone.")

available = sorted(p.stem for p in C.MODELS_DIR.glob("*.keras"))
if not available:
    st.error("No trained models found in models/. Run the training scripts first.")
    st.stop()

choice = st.selectbox("Choose a model", available)
uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    # Model includes its own rescaling, so pass raw 0-255 pixels
    arr = np.array(img.resize(C.IMG_SIZE), dtype=np.float32)[None, ...]
    prob_drone = float(load_model(choice).predict(arr, verbose=0)[0][0])

    if prob_drone > 0.5:
        label, confidence = "DRONE", prob_drone
    else:
        label, confidence = "BIRD", 1 - prob_drone

    st.success(f"Prediction: {label}")
    st.write(f"Confidence: {confidence * 100:.2f}%")
