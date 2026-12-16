import io
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import keras
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(BASE_DIR, "AgriSens-web-app")
CROP_CSV = os.path.join(BASE_DIR, "CROP-RECOMMENDATION", "Crop_recommendation.csv")
DISEASE_MODEL_PATH = os.path.join(
    BASE_DIR, "PLANT-DISEASE-IDENTIFICATION", "trained_plant_disease_model.keras"
)

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]

DISEASE_INFO = {
    "Apple___Apple_scab": "Fungal disease caused by Venturia inaequalis, leading to dark, scabby lesions on leaves and fruit.",
    "Apple___Black_rot": "Fungal infection by Botryosphaeria obtusa causing black, rotten spots on apples, leaves, and bark.",
    "Apple___Cedar_apple_rust": "Fungal disease caused by Gymnosporangium juniperi-virginianae producing yellow-orange spots on leaves and fruit.",
    "Apple___healthy": "No diseases detected; the apple plant appears healthy.",
    "Blueberry___healthy": "No diseases detected; the blueberry plant appears healthy.",
    "Cherry_(including_sour)___Powdery_mildew": "Fungal disease causing white powdery growth on cherry leaves, shoots, and fruit.",
    "Cherry_(including_sour)___healthy": "No diseases detected; the cherry plant appears healthy.",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": "Fungal disease causing rectangular gray lesions on maize leaves, reducing yield.",
    "Corn_(maize)___Common_rust_": "Fungal disease producing reddish-brown pustules on both leaf surfaces.",
    "Corn_(maize)___Northern_Leaf_Blight": "Fungal disease causing cigar-shaped gray-green lesions on corn leaves.",
    "Corn_(maize)___healthy": "No diseases detected; the corn plant appears healthy.",
    "Grape___Black_rot": "Fungal disease causing black spots on grape leaves and shriveled, mummified berries.",
    "Grape___Esca_(Black_Measles)": "Complex fungal disease causing dark wood streaks and spotted leaves and berries.",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Fungal disease causing irregular necrotic spots on grapevine leaves.",
    "Grape___healthy": "No diseases detected; the grapevine appears healthy.",
    "Orange___Haunglongbing_(Citrus_greening)": "Bacterial disease causing yellowing shoots, asymmetrical fruit, and tree decline.",
    "Peach___Bacterial_spot": "Bacterial disease causing small water-soaked spots on peach leaves and fruit.",
    "Peach___healthy": "No diseases detected; the peach tree appears healthy.",
    "Pepper,_bell___Bacterial_spot": "Bacterial disease causing dark water-soaked lesions on bell pepper leaves and fruit.",
    "Pepper,_bell___healthy": "No diseases detected; the bell pepper plant appears healthy.",
    "Potato___Early_blight": "Fungal disease (Alternaria solani) causing concentric ring lesions on potato leaves.",
    "Potato___Late_blight": "Oomycete disease (Phytophthora infestans) causing rapid water-soaked lesions on leaves and tubers.",
    "Potato___healthy": "No diseases detected; the potato plant appears healthy.",
    "Raspberry___healthy": "No diseases detected; the raspberry plant appears healthy.",
    "Soybean___healthy": "No diseases detected; the soybean plant appears healthy.",
    "Squash___Powdery_mildew": "Fungal disease causing white powdery growth on squash leaves and stems.",
    "Strawberry___Leaf_scorch": "Fungal disease causing irregular dark purple spots on strawberry leaves.",
    "Strawberry___healthy": "No diseases detected; the strawberry plant appears healthy.",
    "Tomato___Bacterial_spot": "Bacterial disease causing small water-soaked spots on tomato leaves and fruit.",
    "Tomato___Early_blight": "Fungal disease causing concentric ring lesions on tomato leaves and stems.",
    "Tomato___Late_blight": "Oomycete disease causing large water-soaked lesions and rapid plant decline.",
    "Tomato___Leaf_Mold": "Fungal disease causing yellow upper-leaf spots and olive-gray mold underneath.",
    "Tomato___Septoria_leaf_spot": "Fungal disease causing small circular spots with gray centers on tomato leaves.",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Pest infestation causing stippling, bronzing, and webbing on tomato leaves.",
    "Tomato___Target_Spot": "Fungal disease causing dark concentric lesions on tomato leaves and fruit.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Viral disease transmitted by whiteflies causing leaf yellowing and upward curling.",
    "Tomato___Tomato_mosaic_virus": "Viral disease causing mottling, yellowing, and distortion of tomato leaves.",
    "Tomato___healthy": "No diseases detected; the tomato plant appears healthy.",
}

app = FastAPI(title="Agri Vision AI Local API")

_crop_model = None
_disease_model = None


def get_crop_model():
    global _crop_model
    if _crop_model is None:
        df = pd.read_csv(CROP_CSV)
        X = df[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]]
        y = df["label"]
        x_train, _, y_train, _ = train_test_split(X, y, test_size=0.3, random_state=42)
        model = RandomForestClassifier(n_estimators=20, random_state=5)
        model.fit(x_train, y_train)
        _crop_model = model
    return _crop_model


def get_disease_model():
    global _disease_model
    if _disease_model is None:
        _disease_model = keras.models.load_model(DISEASE_MODEL_PATH)
    return _disease_model


class CropRequest(BaseModel):
    nitrogen: float = Field(..., ge=0, le=200)
    phosphorus: float = Field(..., ge=0, le=200)
    potassium: float = Field(..., ge=0, le=250)
    temperature: float = Field(..., ge=-10, le=60)
    humidity: float = Field(..., ge=0, le=100)
    ph: float = Field(..., ge=0, le=14)
    rainfall: float = Field(..., ge=0, le=600)


@app.post("/api/recommend-crop")
def recommend_crop(payload: CropRequest):
    model = get_crop_model()
    features = np.array(
        [
            [
                payload.nitrogen,
                payload.phosphorus,
                payload.potassium,
                payload.temperature,
                payload.humidity,
                payload.ph,
                payload.rainfall,
            ]
        ]
    )
    prediction = str(model.predict(features)[0])
    probs = model.predict_proba(features)[0]
    confidence = round(float(np.max(probs)) * 100, 1)
    return JSONResponse({"crop": prediction, "confidence": confidence})


@app.post("/api/predict-disease")
async def predict_disease(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((128, 128))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.") from exc

    arr = np.expand_dims(np.array(img, dtype="float32"), axis=0)
    model = get_disease_model()
    preds = model.predict(arr, verbose=0)[0]
    idx = int(np.argmax(preds))
    raw_label = CLASS_NAMES[idx]
    confidence = round(float(np.max(preds)) * 100, 1)

    plant, condition = raw_label.split("___", 1)
    return JSONResponse(
        {
            "raw_label": raw_label,
            "plant": plant.replace("_", " ").replace(",", ""),
            "condition": condition.replace("_", " "),
            "is_healthy": "healthy" in condition.lower(),
            "confidence": confidence,
            "description": DISEASE_INFO.get(
                raw_label, "No additional details available."
            ),
        }
    )


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="static")
