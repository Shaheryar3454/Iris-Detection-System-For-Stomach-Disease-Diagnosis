import os
import cv2
import joblib
import numpy as np

from skimage.feature import graycomatrix, graycoprops


# ============================================================
# PROJECT DIRECTORY
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "svm_iris_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "model",
    "scaler.pkl"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("Loading SVM model...")

model = joblib.load(
    MODEL_PATH
)

print("SVM model loaded successfully.")


# ============================================================
# LOAD SCALER
# ============================================================

print("Loading scaler...")

scaler = joblib.load(
    SCALER_PATH
)

print("Scaler loaded successfully.")


# ============================================================
# PREDICT IRIS FUNCTION
# ============================================================

def predict_iris(image_bytes):

    

    # --------------------------------------------------------
    # STEP 1: Convert uploaded image
    # --------------------------------------------------------

    image_array = np.frombuffer(image_bytes, np.uint8)

    img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Could not read uploaded image.")

    # --------------------------------------------------------
    # STEP 2: SAME PREPROCESSING AS TRAINING
    # --------------------------------------------------------

    img = cv2.resize(img, (224, 224))

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    gray = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )

    gray = gray.astype(np.uint8)

    # --------------------------------------------------------
    # STEP 3: GLCM (Same as Training)
    # --------------------------------------------------------

    glcm = graycomatrix(
        gray,
        distances=[1],
        angles=[
            0,
            np.pi / 4,
            np.pi / 2,
            3 * np.pi / 4
        ],
        levels=256,
        symmetric=True,
        normed=True
    )

    # --------------------------------------------------------
    # STEP 4: Extract Features
    # --------------------------------------------------------

    contrast = graycoprops(glcm, "contrast").mean()

    dissimilarity = graycoprops(glcm, "dissimilarity").mean()

    homogeneity = graycoprops(glcm, "homogeneity").mean()

    energy = graycoprops(glcm, "energy").mean()

    correlation = graycoprops(glcm, "correlation").mean()

    ASM = graycoprops(glcm, "ASM").mean()

    # --------------------------------------------------------
    # STEP 5: Feature Order
    # MUST match train_model.py
    # --------------------------------------------------------

    features = np.array([[
        contrast,
        dissimilarity,
        homogeneity,
        energy,
        correlation,
        ASM
    ]], dtype=np.float64)

    # --------------------------------------------------------
    # STEP 6: Scale
    # --------------------------------------------------------

    scaled_features = scaler.transform(features)

    # --------------------------------------------------------
    # STEP 7: Predict
    # --------------------------------------------------------

    prediction = model.predict(scaled_features)[0]

    confidence = None

    if hasattr(model, "predict_proba"):

        probs = model.predict_proba(scaled_features)

        confidence = round(float(np.max(probs) * 100), 2)

    # --------------------------------------------------------
    # STEP 8: Label Mapping
    # --------------------------------------------------------

    if prediction == 0:
        predicted_class = "Normal"
    else:
        predicted_class = "Abnormal"

    # --------------------------------------------------------
    # STEP 9: Return
    # --------------------------------------------------------

    return {

        "success": True,

        "prediction": predicted_class,

        "confidence": confidence,

        "features": {

            "contrast": float(contrast),

            "dissimilarity": float(dissimilarity),

            "homogeneity": float(homogeneity),

            "energy": float(energy),

            "correlation": float(correlation),

            "ASM": float(ASM)

        }

    }
from fastapi import FastAPI, UploadFile, File

app = FastAPI(title="Iris Disease Detection API")


@app.get("/")
def home():
    return {"message": "API is running successfully"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    result = predict_iris(image_bytes)
    return result
#python -m uvicorn backend:app --reload