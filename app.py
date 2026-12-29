import os

import cv2
import joblib
import numpy as np

from skimage.feature import graycomatrix, graycoprops

from fastapi import FastAPI, UploadFile, File


# =========================================================
# 1. FASTAPI APPLICATION
# =========================================================

app = FastAPI(

    title="Iris Disease Detection API",

    description=
    "GLCM + SVM Iris Disease Classification API",

    version="1.0"

)


# =========================================================
# 2. MODEL PATHS
# =========================================================

MODEL_PATH = os.path.join(
    "model",
    "svm_iris_model.pkl"
)

SCALER_PATH = os.path.join(
    "model",
    "scaler.pkl"
)


# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

model = joblib.load(
    MODEL_PATH
)


# =========================================================
# 4. LOAD TRAINED SCALER
# =========================================================

scaler = joblib.load(
    SCALER_PATH
)


# =========================================================
# 5. GLCM FEATURE EXTRACTION
# =========================================================

def extract_glcm_features(image):

    # -----------------------------------------
    # Resize
    # -----------------------------------------

    image = cv2.resize(
        image,
        (224, 224)
    )


    # -----------------------------------------
    # Convert BGR to Grayscale
    # -----------------------------------------

    if len(image.shape) == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image


    # -----------------------------------------
    # Normalize
    # -----------------------------------------

    gray = cv2.normalize(
        gray,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )


    # -----------------------------------------
    # uint8
    # -----------------------------------------

    gray = gray.astype(
        np.uint8
    )


    # -----------------------------------------
    # GLCM
    # -----------------------------------------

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


    # -----------------------------------------
    # GLCM FEATURES
    # -----------------------------------------

    contrast = graycoprops(
        glcm,
        "contrast"
    ).mean()


    dissimilarity = graycoprops(
        glcm,
        "dissimilarity"
    ).mean()


    homogeneity = graycoprops(
        glcm,
        "homogeneity"
    ).mean()


    energy = graycoprops(
        glcm,
        "energy"
    ).mean()


    correlation = graycoprops(
        glcm,
        "correlation"
    ).mean()


    ASM = graycoprops(
        glcm,
        "ASM"
    ).mean()


    # -----------------------------------------
    # SAME FEATURE ORDER AS TRAINING
    # -----------------------------------------

    features = np.array([

        contrast,
        dissimilarity,
        homogeneity,
        energy,
        correlation,
        ASM

    ], dtype=np.float64)


    return features


# =========================================================
# 6. LABEL MAPPING
# =========================================================

LABEL_MAP = {

    0: "Normal",

    1: "Abnormal"

}


# =========================================================
# 7. HOME ROUTE
# =========================================================

@app.get("/")
def home():

    return {

        "success": True,

        "message":
        "Iris Disease Detection API is running",

        "model":
        "SVM",

        "feature_extraction":
        "GLCM",

        "features": [

            "Contrast",
            "Dissimilarity",
            "Homogeneity",
            "Energy",
            "Correlation",
            "ASM"

        ]

    }


# =========================================================
# 8. PREDICTION ROUTE
# =========================================================

@app.post("/predict")
async def predict(

    file: UploadFile = File(...)

):

    try:

        # =============================================
        # READ IMAGE
        # =============================================

        image_bytes = await file.read()


        # =============================================
        # CONVERT BYTES TO NUMPY
        # =============================================

        image_array = np.frombuffer(
            image_bytes,
            np.uint8
        )


        # =============================================
        # DECODE IMAGE
        # =============================================

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )


        # =============================================
        # CHECK IMAGE
        # =============================================

        if image is None:

            return {

                "success": False,

                "message":
                "Invalid image file."

            }


        # =============================================
        # EXTRACT GLCM FEATURES
        # =============================================

        features = extract_glcm_features(
            image
        )


        # =============================================
        # DEBUG FEATURES
        # =============================================

        print("\n================================")
        print("GLCM FEATURES")
        print("================================")

        print("Contrast:", features[0])
        print("Dissimilarity:", features[1])
        print("Homogeneity:", features[2])
        print("Energy:", features[3])
        print("Correlation:", features[4])
        print("ASM:", features[5])


        # =============================================
        # RESHAPE
        # =============================================

        features = features.reshape(
            1,
            -1
        )


        # =============================================
        # APPLY SCALER
        # =============================================

        features_scaled = scaler.transform(
            features
        )


        # =============================================
        # PREDICT CLASS
        # =============================================

        prediction_numeric = model.predict(
            features_scaled
        )[0]


        # =============================================
        # PREDICT PROBABILITIES
        # =============================================

        probabilities = model.predict_proba(
            features_scaled
        )[0]


        # =============================================
        # GET MODEL CLASS ORDER
        # =============================================

        model_classes = model.classes_


        # =============================================
        # INITIALIZE PROBABILITIES
        # =============================================

        normal_probability = 0.0

        abnormal_probability = 0.0


        # =============================================
        # MATCH PROBABILITIES WITH CLASS IDs
        # =============================================

        for class_id, probability in zip(
            model_classes,
            probabilities
        ):

            if int(class_id) == 0:

                normal_probability = (
                    float(probability) * 100
                )

            elif int(class_id) == 1:

                abnormal_probability = (
                    float(probability) * 100
                )


        # =============================================
        # CONFIDENCE
        # =============================================

        confidence = max(
            normal_probability,
            abnormal_probability
        )


        # =============================================
        # CONVERT CLASS ID TO LABEL
        # =============================================

        prediction_label = LABEL_MAP.get(
            int(prediction_numeric),
            "Unknown"
        )


        # =============================================
        # DEBUG RESULT
        # =============================================

        print("\n================================")
        print("PREDICTION RESULT")
        print("================================")

        print(
            "Prediction Class:",
            int(prediction_numeric)
        )

        print(
            "Prediction:",
            prediction_label
        )

        print(
            "Normal Probability:",
            round(normal_probability, 2),
            "%"
        )

        print(
            "Abnormal Probability:",
            round(abnormal_probability, 2),
            "%"
        )

        print(
            "Confidence:",
            round(confidence, 2),
            "%"
        )


        # =============================================
        # RETURN RESULT
        # =============================================

        return {

            "success": True,

            "prediction":
            prediction_label,

            "class_id":
            int(prediction_numeric),

            "confidence":
            round(
                float(confidence),
                2
            ),

            "normal_probability":
            round(
                float(normal_probability),
                2
            ),

            "abnormal_probability":
            round(
                float(abnormal_probability),
                2
            )

        }


    except Exception as e:

        print(
            "Prediction Error:",
            str(e)
        )

        return {

            "success": False,

            "message":
            str(e)

        }
    #python -m streamlit run app.py
