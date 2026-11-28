import io
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from tensorflow import keras

import config as C

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"

app = FastAPI(title="Bird vs Drone Classifier")

# Model ek baar startup par load hota hai (free plan ki memory bachane ke liye sirf MobileNet)
model = keras.models.load_model(C.MODELS_DIR / "mobilenet.keras")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ("image/jpeg", "image/png"):
        raise HTTPException(status_code=400, detail="Sirf JPG ya PNG image upload karo")

    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Image read nahi ho paayi")

    # Model ke andar rescaling layer hai, isliye raw 0-255 pixels bhejte hain
    arr = np.array(img.resize(C.IMG_SIZE), dtype=np.float32)[None, ...]
    prob_drone = float(model.predict(arr, verbose=0)[0][0])
    prob_bird = 1 - prob_drone

    is_drone = prob_drone > 0.5
    confidence = prob_drone if is_drone else prob_bird

    return {
        "label": "DRONE" if is_drone else "BIRD",
        "confidence": round(confidence * 100, 2),
        "prob_bird": round(prob_bird * 100, 2),
        "prob_drone": round(prob_drone * 100, 2),
    }
