import os
import cv2
import joblib
import numpy as np

from skimage.feature import graycomatrix, graycoprops

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = BASE_DIR

MODEL_DIR = os.path.join(BASE_DIR, "model")

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "svm_iris_model.pkl"
)

SCALER_PATH = os.path.join(
    MODEL_DIR,
    "scaler.pkl"
)


# =========================================================
# AUGMENTATION CONFIGURATION
# =========================================================

# Approximately how many training images
# we want for EACH class.

TARGET_IMAGES_PER_CLASS = 1000


# Random seed for reproducibility

RANDOM_SEED = 42

np.random.seed(
    RANDOM_SEED
)


# =========================================================
# CREATE MODEL DIRECTORY
# =========================================================

os.makedirs(
    MODEL_DIR,
    exist_ok=True
)


# =========================================================
# 2. GLCM FEATURE EXTRACTION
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
    # GLCM Properties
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
    # IMPORTANT FEATURE ORDER
    #
    # This exact order MUST be used
    # in app.py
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
# 3. IMAGE AUGMENTATION
# =========================================================

def augment_image(image):

    """
    Apply random but realistic transformations
    to create a new training image.

    This function is ONLY used for training data.
    """

    augmented = image.copy()


    # -----------------------------------------
    # 1. Random Rotation
    # -----------------------------------------

    angle = np.random.uniform(

        -15,

        15

    )


    height, width = augmented.shape[:2]


    center = (

        width // 2,

        height // 2

    )


    rotation_matrix = cv2.getRotationMatrix2D(

        center,

        angle,

        1.0

    )


    augmented = cv2.warpAffine(

        augmented,

        rotation_matrix,

        (width, height),

        borderMode=cv2.BORDER_REFLECT

    )


    # -----------------------------------------
    # 2. Random Brightness
    # -----------------------------------------

    brightness = np.random.randint(

        -20,

        21

    )


    augmented = cv2.convertScaleAbs(

        augmented,

        alpha=1.0,

        beta=brightness

    )


    # -----------------------------------------
    # 3. Random Contrast
    # -----------------------------------------

    contrast_factor = np.random.uniform(

        0.90,

        1.10

    )


    augmented = cv2.convertScaleAbs(

        augmented,

        alpha=contrast_factor,

        beta=0

    )


    # -----------------------------------------
    # 4. Random Small Translation
    # -----------------------------------------

    tx = np.random.randint(

        -10,

        11

    )


    ty = np.random.randint(

        -10,

        11

    )


    translation_matrix = np.float32([

        [1, 0, tx],

        [0, 1, ty]

    ])


    augmented = cv2.warpAffine(

        augmented,

        translation_matrix,

        (width, height),

        borderMode=cv2.BORDER_REFLECT

    )


    # -----------------------------------------
    # 5. Random Gaussian Noise
    # -----------------------------------------

    if np.random.random() < 0.20:

        noise = np.random.normal(

            0,

            5,

            augmented.shape

        )


        augmented = augmented.astype(

            np.float32

        ) + noise


        augmented = np.clip(

            augmented,

            0,

            255

        ).astype(

            np.uint8

        )


    return augmented

print("=" * 50)
print("BASE_DIR:", BASE_DIR)
print("DATASET_DIR:", DATASET_DIR)

print(
    "Normal Exists:",
    os.path.exists(os.path.join(DATASET_DIR, "Normal Dataset"))
)

print(
    "Abnormal Exists:",
    os.path.exists(os.path.join(DATASET_DIR, "Abnormal Dataset"))
)

print("=" * 50)
# =========================================================
# 4. LABEL MAPPING
# =========================================================

LABEL_MAP = {

    "Normal Dataset": 0,

    "Abnormal Dataset": 1

}


# =========================================================
# 5. LOAD ORIGINAL DATASET
# =========================================================

all_images = []

all_labels = []


print("\n========================================")
print("LOADING ORIGINAL DATASET")
print("========================================")


for class_name, label in LABEL_MAP.items():

    class_path = os.path.join(

        DATASET_DIR,

        class_name

    )


    if not os.path.exists(class_path):

        print(

            f"ERROR: Folder not found: "
            f"{class_path}"

        )

        continue


    class_images = []


    for filename in os.listdir(

        class_path

    ):

        file_path = os.path.join(

            class_path,

            filename

        )


        # -------------------------------------
        # Read image
        # -------------------------------------

        image = cv2.imread(

            file_path

        )


        if image is None:

            print(

                f"Skipping invalid image: "
                f"{filename}"

            )

            continue


        class_images.append(

            image

        )


    print(

        f"{class_name}: "
        f"{len(class_images)} original images"

    )


    for image in class_images:

        all_images.append(

            image

        )

        all_labels.append(

            label

        )


# =========================================================
# 6. CHECK DATASET
# =========================================================

if len(all_images) == 0:

    raise ValueError(

        "No images found. "
        "Check your dataset folder."

    )


all_labels = np.array(

    all_labels

)


print("\n========================================")
print("ORIGINAL DATASET DISTRIBUTION")
print("========================================")


for class_name, label in LABEL_MAP.items():

    count = np.sum(

        all_labels == label

    )

    print(

        f"{class_name}: {count}"

    )


# =========================================================
# 7. TRAIN TEST SPLIT
# =========================================================
# IMPORTANT:
#
# We split ORIGINAL images FIRST.
#
# Augmentation will ONLY be applied
# to the training images.
# =========================================================

train_images, test_images, train_labels, test_labels = train_test_split(

    all_images,

    all_labels,

    test_size=0.20,

    random_state=RANDOM_SEED,

    stratify=all_labels

)


print("\n========================================")
print("TRAIN TEST SPLIT")
print("========================================")


print(

    "Training original images:",

    len(train_images)

)


print(

    "Testing original images:",

    len(test_images)

)


# =========================================================
# 8. CREATE AUGMENTED TRAINING DATA
# =========================================================

augmented_train_images = []

augmented_train_labels = []


print("\n========================================")
print("STARTING DATA AUGMENTATION")
print("========================================")


for class_name, label in LABEL_MAP.items():

    # -----------------------------------------
    # Get training images of current class
    # -----------------------------------------

    class_train_images = [

        image

        for image, image_label

        in zip(

            train_images,

            train_labels

        )

        if image_label == label

    ]


    original_count = len(

        class_train_images

    )


    print(

        f"\n{class_name} original "
        f"training images: "
        f"{original_count}"

    )


    # -----------------------------------------
    # Add original training images
    # -----------------------------------------

    for image in class_train_images:

        augmented_train_images.append(

            image

        )

        augmented_train_labels.append(

            label

        )


    # -----------------------------------------
    # Generate augmented images
    # -----------------------------------------

    while len([

        x for x

        in augmented_train_labels

        if x == label

    ]) < TARGET_IMAGES_PER_CLASS:

        # Randomly select original training image

        random_index = np.random.randint(

            0,

            original_count

        )


        original_image = class_train_images[

            random_index

        ]


        # Create augmented image

        new_image = augment_image(

            original_image

        )


        # Add image

        augmented_train_images.append(

            new_image

        )


        # Add label

        augmented_train_labels.append(

            label

        )


    final_count = len([

        x for x

        in augmented_train_labels

        if x == label

    ])


    print(

        f"{class_name} final training "
        f"images: {final_count}"

    )


# =========================================================
# 9. EXTRACT GLCM FEATURES
# =========================================================

print("\n========================================")
print("EXTRACTING GLCM FEATURES")
print("========================================")


X_train = []


for index, image in enumerate(

    augmented_train_images

):

    try:

        features = extract_glcm_features(

            image

        )


        X_train.append(

            features

        )


    except Exception as e:

        print(

            f"Feature extraction error "
            f"at image {index}: {e}"

        )


X_train = np.array(

    X_train,

    dtype=np.float64

)


y_train = np.array(

    augmented_train_labels,

    dtype=np.int32

)


# =========================================================
# 10. EXTRACT TEST FEATURES
# =========================================================

X_test = []


for image in test_images:

    features = extract_glcm_features(

        image

    )


    X_test.append(

        features

    )


X_test = np.array(

    X_test,

    dtype=np.float64

)


y_test = np.array(

    test_labels,

    dtype=np.int32

)


print(

    "\nTraining feature shape:",

    X_train.shape

)


print(

    "Testing feature shape:",

    X_test.shape

)


# =========================================================
# 11. FINAL CLASS DISTRIBUTION
# =========================================================

print("\n========================================")
print("FINAL TRAINING DISTRIBUTION")
print("========================================")


for class_name, label in LABEL_MAP.items():

    count = np.sum(

        y_train == label

    )

    print(

        f"{class_name}: {count}"

    )


print("\n========================================")
print("FINAL TEST DISTRIBUTION")
print("========================================")


for class_name, label in LABEL_MAP.items():

    count = np.sum(

        y_test == label

    )

    print(

        f"{class_name}: {count}"

    )


# =========================================================
# 12. STANDARD SCALER
# =========================================================

print("\n========================================")
print("FEATURE SCALING")
print("========================================")


scaler = StandardScaler()


X_train_scaled = scaler.fit_transform(

    X_train

)


X_test_scaled = scaler.transform(

    X_test

)


# =========================================================
# 13. TRAIN SVM
# =========================================================

print("\n========================================")
print("TRAINING SVM")
print("========================================")


model = SVC(

    kernel="rbf",

    C=10,

    gamma="scale",

    probability=True,

    random_state=RANDOM_SEED

)


model.fit(

    X_train_scaled,

    y_train

)


print(

    "SVM training completed."

)


# =========================================================
# 14. TEST MODEL
# =========================================================

print("\n========================================")
print("TESTING MODEL")
print("========================================")


y_pred = model.predict(

    X_test_scaled

)


# =========================================================
# 15. EVALUATION
# =========================================================

accuracy = accuracy_score(

    y_test,

    y_pred

)


print("\n========================================")
print("MODEL EVALUATION")
print("========================================")


print(

    f"Accuracy: "
    f"{accuracy * 100:.2f}%"

)


print("\nClassification Report:")


print(

    classification_report(

        y_test,

        y_pred,

        labels=[0, 1],

        target_names=[

            "Normal",

            "Abnormal"

        ],

        zero_division=0

    )

)


print("\nConfusion Matrix:")


print(

    confusion_matrix(

        y_test,

        y_pred,

        labels=[0, 1]

    )

)


# =========================================================
# 16. SAVE MODEL
# =========================================================

joblib.dump(

    model,

    MODEL_PATH

)


# =========================================================
# 17. SAVE SCALER
# =========================================================

joblib.dump(

    scaler,

    SCALER_PATH

)


# =========================================================
# 18. COMPLETION
# =========================================================

print("\n========================================")
print("TRAINING COMPLETED SUCCESSFULLY")
print("========================================")


print(

    "Model saved at:",

    MODEL_PATH

)


print(

    "Scaler saved at:",

    SCALER_PATH

)


print("\nFeature Order:")

print(

    "1. Contrast"

)

print(

    "2. Dissimilarity"

)

print(

    "3. Homogeneity"

)

print(

    "4. Energy"

)

print(

    "5. Correlation"

)

print(

    "6. ASM"

)