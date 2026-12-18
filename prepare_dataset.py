
# ============================================================
# FRUIT CLASSIFICATION USING GLCM + HSV + LIGHTGBM
# ============================================================

import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import graycomatrix, graycoprops

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

from lightgbm import LGBMClassifier


# ============================================================
# 1. SETTINGS
# ============================================================

SOURCE_FOLDER = os.path.join(
    "image", "natural", "validation"
)

IMAGE_SIZE = (128, 128)

RANDOM_STATE = 42

TEST_SIZE = 0.20


# ============================================================
# 2. LOAD FRUIT IMAGE PATHS
# ============================================================

image_paths = []
labels = []

fruit_classes = sorted([
    folder for folder in os.listdir(SOURCE_FOLDER)
    if os.path.isdir(os.path.join(SOURCE_FOLDER, folder))
])

print("Fruit Classes:", fruit_classes)
print("Number of Classes:", len(fruit_classes))

if len(fruit_classes) < 2:
    raise ValueError("Fruit folders not found. Check SOURCE_FOLDER.")

extensions = (".jpg", ".jpeg", ".png", ".bmp")

for fruit in fruit_classes:

    folder_path = os.path.join(SOURCE_FOLDER, fruit)

    count = 0

    for filename in os.listdir(folder_path):

        if filename.lower().endswith(extensions):

            path = os.path.join(folder_path, filename)

            image_paths.append(path)
            labels.append(fruit)

            count += 1

    print(fruit, ":", count, "images")

print("\nTotal Images:", len(image_paths))

if len(image_paths) == 0:
    raise ValueError("No images found.")

# Require enough examples for stratified splitting and CV
for fruit in fruit_classes:
    if labels.count(fruit) < 4:
        raise ValueError(
            f"At least 4 images are required for {fruit}."
        )


# ============================================================
# 3. SPLIT DATASET
# ============================================================

X_train_paths, X_test_paths, y_train, y_test = train_test_split(
    image_paths,
    labels,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=labels
)

print("\nTraining Images:", len(X_train_paths))
print("Validation Images:", len(X_test_paths))


# ============================================================
# 4. FEATURE EXTRACTION: GLCM + HSV
# ============================================================

def extract_features(image_path):

    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Cannot read image: " + image_path)

    img = cv2.resize(img, IMAGE_SIZE)

    features = []

    # --------------------------------------------------------
    # A. HSV COLOUR HISTOGRAM
    # --------------------------------------------------------

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    hist = cv2.calcHist(
        [hsv],
        [0, 1, 2],
        None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    hist = cv2.normalize(hist, hist).flatten()

    features.extend(hist)

    # --------------------------------------------------------
    # B. GLCM TEXTURE FEATURES
    # --------------------------------------------------------

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Reduce gray levels from 256 to 64
    gray = (gray // 4).astype(np.uint8)

    distances = [1, 3, 5]

    angles = [
        0,
        np.pi / 4,
        np.pi / 2,
        3 * np.pi / 4
    ]

    glcm = graycomatrix(
        gray,
        distances=distances,
        angles=angles,
        levels=64,
        symmetric=True,
        normed=True
    )

    properties = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation"
    ]

    for prop in properties:

        values = graycoprops(glcm, prop)

        features.extend(values.flatten())

    return features


# ============================================================
# 5. EXTRACT TRAINING FEATURES
# ============================================================

print("\nExtracting Training Features...")

X_train = []

for i, path in enumerate(X_train_paths):

    X_train.append(extract_features(path))

    if (i + 1) % 50 == 0:
        print("Training processed:", i + 1)


X_train = np.asarray(X_train, dtype=np.float32)


# ============================================================
# 6. EXTRACT VALIDATION FEATURES
# ============================================================

print("\nExtracting Validation Features...")

X_test = []

for i, path in enumerate(X_test_paths):

    X_test.append(extract_features(path))

    if (i + 1) % 50 == 0:
        print("Validation processed:", i + 1)


X_test = np.asarray(X_test, dtype=np.float32)

print("\nTraining Feature Shape:", X_train.shape)
print("Validation Feature Shape:", X_test.shape)


# ============================================================
# 7. ENCODE LABELS
# ============================================================

le = LabelEncoder()

y_train_encoded = le.fit_transform(y_train)

y_test_encoded = le.transform(y_test)

number_of_classes = len(le.classes_)

print("\nClasses:", le.classes_)
print("Number of Classes:", number_of_classes)


# ============================================================
# 8. LIGHTGBM MODEL
# ============================================================

print("\nStarting LightGBM Hyperparameter Tuning...")

model = LGBMClassifier(
    objective="multiclass",
    random_state=RANDOM_STATE,
    verbosity=-1,
    n_jobs=1
)

param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [15, 20, 31, 40, 50],
    "max_depth": [-1, 5, 10, 15],
    "min_child_samples": [5, 10, 15, 20],
    "subsample": [0.8, 0.9, 1.0],
    "colsample_bytree": [0.8, 0.9, 1.0]
}

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_grid,
    n_iter=15,
    scoring="accuracy",
    cv=3,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1
)

search.fit(X_train, y_train_encoded)

lgb_model = search.best_estimator_

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross Validation Accuracy:")
print(search.best_score_ * 100, "%")


# ============================================================
# 9. VALIDATION PREDICTION
# ============================================================

print("\nPredicting Validation Images...")

y_prediction = lgb_model.predict(X_test)


# ============================================================
# 10. ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test_encoded,
    y_prediction
)

print("\n====================================")
print("VALIDATION ACCURACY:", round(accuracy * 100, 2), "%")
print("====================================")


# ============================================================
# 11. CLASSIFICATION REPORT
# ============================================================

print("\nCLASSIFICATION REPORT:\n")

print(
    classification_report(
        y_test_encoded,
        y_prediction,
        labels=np.arange(number_of_classes),
        target_names=le.classes_,
        zero_division=0
    )
)


# ============================================================
# 12. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test_encoded,
    y_prediction,
    labels=np.arange(number_of_classes)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=le.classes_
)

fig, ax = plt.subplots(figsize=(11, 8))

disp.plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

plt.title("GLCM + HSV + LightGBM Fruit Classification")

plt.tight_layout()

plt.savefig(
    "fruit_confusion_matrix.png",
    dpi=300
)

plt.show()


# ============================================================
# 13. SAVE MODEL
# ============================================================

joblib.dump(
    lgb_model,
    "fruit_lightgbm_model.pkl"
)

joblib.dump(
    le,
    "fruit_label_encoder.pkl"
)

print("\nModel saved successfully!")

print("1. fruit_lightgbm_model.pkl")
print("2. fruit_label_encoder.pkl")
print("3. fruit_confusion_matrix.png")

print("\nPROJECT COMPLETED!")
