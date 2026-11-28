import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

import config as C

st.set_page_config(page_title="Bird vs Drone Classifier", page_icon="🛸", layout="centered")

CSS = """
<style>
.stApp {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    color: #e8f1f5;
}
.block-container { max-width: 780px; padding-top: 2.5rem; padding-bottom: 2rem; }
h1 { font-weight: 800; letter-spacing: -0.5px; }
.hero { text-align: center; margin-bottom: 1.5rem; }
.hero p { color: #b8cfd9; font-size: 1.05rem; margin-top: 0.3rem; }
.card {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 18px;
    padding: 1.4rem 1.6rem;
    margin-top: 1rem;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
.badge {
    display: inline-block;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    font-weight: 800;
    font-size: 0.95rem;
    letter-spacing: 0.8px;
}
.badge-bird { background: #1f8a5b; color: #eafff5; }
.badge-drone { background: #c2410c; color: #fff4ec; }
.conf-label { color: #b8cfd9; font-size: 0.9rem; margin-top: 1rem; }
.conf-value { font-size: 2.4rem; font-weight: 800; line-height: 1.1; }
div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.05);
    border: 1px dashed rgba(255, 255, 255, 0.3);
    border-radius: 14px;
}
div[data-testid="stMetricValue"] { color: #ffffff; }
.footer { text-align: center; color: #7f9aa6; font-size: 0.85rem; margin-top: 2.5rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model(name):
    return keras.models.load_model(C.MODELS_DIR / f"{name}.keras")


st.markdown(
    """
    <div class="hero">
        <h1>🛸 Bird vs Drone Classifier</h1>
        <p>Aerial image upload karo, model batayega ki ye bird hai ya drone.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

available = sorted((p.stem for p in C.MODELS_DIR.glob("*.keras")), key=lambda n: n != "mobilenet")
if not available:
    st.error("No trained models found in models/. Run the training scripts first.")
    st.stop()

choice = st.selectbox("Model", available)
uploaded = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    # Model includes its own rescaling, so pass raw 0-255 pixels
    arr = np.array(img.resize(C.IMG_SIZE), dtype=np.float32)[None, ...]
    prob_drone = float(load_model(choice).predict(arr, verbose=0)[0][0])
    prob_bird = 1 - prob_drone

    is_drone = prob_drone > 0.5
    label = "DRONE" if is_drone else "BIRD"
    badge_class = "badge-drone" if is_drone else "badge-bird"
    confidence = prob_drone if is_drone else prob_bird

    st.markdown(
        f"""
        <div class="card">
            <span class="badge {badge_class}">{label}</span>
            <div class="conf-label">Confidence</div>
            <div class="conf-value">{confidence * 100:.2f}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.progress(confidence)

    col1, col2 = st.columns(2)
    col1.metric("Bird probability", f"{prob_bird * 100:.2f}%")
    col2.metric("Drone probability", f"{prob_drone * 100:.2f}%")
else:
    st.info("Image upload karo, to prediction yahan dikhega.")

st.markdown('<div class="footer">Built with TensorFlow, MobileNet and Streamlit</div>', unsafe_allow_html=True)
