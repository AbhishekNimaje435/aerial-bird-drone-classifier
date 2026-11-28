import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

import config as C

st.set_page_config(page_title="Bird vs Drone Classifier", page_icon="🛸", layout="centered")

CSS = """
<style>
header[data-testid="stHeader"], footer { visibility: hidden; height: 0; }
#MainMenu { visibility: hidden; }

@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(14px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes pulseGlow {
    0%, 100% { box-shadow: 0 0 18px rgba(34, 197, 94, 0.35); }
    50% { box-shadow: 0 0 34px rgba(34, 197, 94, 0.65); }
}
@keyframes pulseGlowOrange {
    0%, 100% { box-shadow: 0 0 18px rgba(249, 115, 22, 0.35); }
    50% { box-shadow: 0 0 34px rgba(249, 115, 22, 0.65); }
}

.stApp {
    background: linear-gradient(-45deg, #0b1d2a, #12364a, #0e2f3f, #1c4a5e);
    background-size: 400% 400%;
    animation: gradientShift 16s ease infinite;
    color: #e8f1f5;
    font-family: "Segoe UI", system-ui, sans-serif;
}
.block-container { max-width: 800px; padding-top: 2rem; padding-bottom: 3rem; }

.hero { text-align: center; margin: 1rem 0 2rem 0; animation: fadeUp 0.7s ease both; }
.hero h1 {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.5px; margin: 0;
    background: linear-gradient(90deg, #7dd3fc, #a7f3d0, #fdba74);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.hero p { color: #b8cfd9; font-size: 1.05rem; margin-top: 0.6rem; }
.chip-row { margin-top: 0.9rem; }
.chip {
    display: inline-block; margin: 0 4px; padding: 0.25rem 0.8rem; border-radius: 999px;
    font-size: 0.78rem; color: #cfe6ef; background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.15);
}

.glass {
    background: rgba(255, 255, 255, 0.06);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 20px;
    padding: 1.4rem 1.6rem;
    margin-top: 1.1rem;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
    animation: fadeUp 0.6s ease both;
}

div[data-testid="stFileUploader"] section {
    background: rgba(255, 255, 255, 0.05);
    border: 2px dashed rgba(125, 211, 252, 0.45);
    border-radius: 16px;
    transition: all 0.25s ease;
}
div[data-testid="stFileUploader"] section:hover {
    border-color: #7dd3fc;
    background: rgba(125, 211, 252, 0.08);
}
div[data-testid="stSelectbox"] > div > div {
    background: rgba(255, 255, 255, 0.06);
    border-radius: 12px;
}
div[data-testid="stImage"] img {
    border-radius: 16px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.35);
}

.result-bird { border: 1px solid rgba(34, 197, 94, 0.55); animation: fadeUp 0.6s ease both, pulseGlow 3s ease-in-out infinite; }
.result-drone { border: 1px solid rgba(249, 115, 22, 0.55); animation: fadeUp 0.6s ease both, pulseGlowOrange 3s ease-in-out infinite; }

.label-badge {
    display: inline-block; padding: 0.45rem 1.1rem; border-radius: 999px;
    font-weight: 800; font-size: 0.95rem; letter-spacing: 1.2px;
}
.badge-bird { background: linear-gradient(90deg, #16a34a, #22c55e); color: #ffffff; }
.badge-drone { background: linear-gradient(90deg, #ea580c, #f97316); color: #ffffff; }

.conf-label { color: #9fb8c4; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px; margin-top: 1rem; }
.conf-value { font-size: 2.8rem; font-weight: 800; line-height: 1.1; color: #ffffff; }

.bar-row { margin-top: 1rem; }
.bar-head { display: flex; justify-content: space-between; font-size: 0.9rem; color: #cfe6ef; margin-bottom: 0.35rem; }
.bar-track { width: 100%; height: 12px; background: rgba(255, 255, 255, 0.1); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 999px; transition: width 0.8s ease; }
.fill-bird { background: linear-gradient(90deg, #22c55e, #86efac); }
.fill-drone { background: linear-gradient(90deg, #f97316, #fdba74); }

.footer { text-align: center; color: #6f8d99; font-size: 0.85rem; margin-top: 2.5rem; }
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
        <p>Aerial image upload karo, AI batayega ki ye bird hai ya drone.</p>
        <div class="chip-row">
            <span class="chip">Deep Learning</span>
            <span class="chip">MobileNet</span>
            <span class="chip">99% Test Accuracy</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

available = sorted((p.stem for p in C.MODELS_DIR.glob("*.keras")), key=lambda n: n != "mobilenet")
if not available:
    st.error("No trained models found in models/. Run the training scripts first.")
    st.stop()

st.markdown('<div class="glass">', unsafe_allow_html=True)
choice = st.selectbox("Model select karo", available)
uploaded = st.file_uploader("Aerial image upload karo", type=["jpg", "jpeg", "png"])
st.markdown("</div>", unsafe_allow_html=True)

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    # Model includes its own rescaling, so pass raw 0-255 pixels
    arr = np.array(img.resize(C.IMG_SIZE), dtype=np.float32)[None, ...]
    prob_drone = float(load_model(choice).predict(arr, verbose=0)[0][0])
    prob_bird = 1 - prob_drone

    is_drone = prob_drone > 0.5
    label = "DRONE" if is_drone else "BIRD"
    confidence = prob_drone if is_drone else prob_bird
    result_class = "result-drone" if is_drone else "result-bird"
    badge_class = "badge-drone" if is_drone else "badge-bird"

    st.markdown(
        f"""
        <div class="glass {result_class}">
            <span class="label-badge {badge_class}">{label}</span>
            <div class="conf-label">Confidence</div>
            <div class="conf-value">{confidence * 100:.2f}%</div>

            <div class="bar-row">
                <div class="bar-head"><span>🐦 Bird</span><span>{prob_bird * 100:.2f}%</span></div>
                <div class="bar-track"><div class="bar-fill fill-bird" style="width:{prob_bird * 100:.2f}%"></div></div>
            </div>
            <div class="bar-row">
                <div class="bar-head"><span>🛸 Drone</span><span>{prob_drone * 100:.2f}%</span></div>
                <div class="bar-track"><div class="bar-fill fill-drone" style="width:{prob_drone * 100:.2f}%"></div></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="glass" style="text-align:center;">Image upload karo, to prediction aur probability bars yahan dikhenge.</div>',
        unsafe_allow_html=True,
    )

with st.expander("Model ke baare mein"):
    st.write(
        "Ye model ImageNet pretrained MobileNet ke upar fine-tune kiya gaya hai. "
        "Test set (215 images) par accuracy 99.07% aur F1 score 0.989 hai. "
        "Inference ke liye image 224x224 par resize hoti hai."
    )

st.markdown('<div class="footer">Built with TensorFlow, MobileNet and Streamlit</div>', unsafe_allow_html=True)
