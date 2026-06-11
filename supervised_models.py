#  Color Recognition AI — supervised_models.py
#  KNN and SVM Models

import pandas as pd
import numpy as np
import warnings
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

warnings.filterwarnings('ignore')


def load_and_prepare_data(csv_path="colors.csv"):
    """Loads data from the CSV file."""
    data = pd.read_csv(csv_path)
    X = data[['Red', 'Green', 'Blue']].values
    y = data['Color Name'].values
    return X, y


# Global variables so models don't retrain on every call
knn_model    = None
svm_model    = None
dataset_dict = {}   # Stores actual RGBs per color name for SVM confidence calculation


def train_knn():
    """Trains the KNN model."""
    global knn_model
    X, y = load_and_prepare_data()
    knn_model = KNeighborsClassifier(n_neighbors=1)
    knn_model.fit(X, y)


def predict_knn(rgb_tuple):
    """Returns prediction and confidence from KNN."""
    global knn_model
    if knn_model is None:
        train_knn()

    input_data = np.array([rgb_tuple])
    predicted_color = knn_model.predict(input_data)[0]

    distances, _ = knn_model.kneighbors(input_data)
    distance = distances[0][0]
    confidence = max(0.0, 100.0 - (distance / 4.41))

    return {
        "color_name": str(predicted_color),
        "confidence": round(float(confidence), 1),
        "algorithm":  "KNN"
    }


def train_svm():
    """Trains the SVM model."""
    global svm_model, dataset_dict
    X, y = load_and_prepare_data()

    # Save the actual RGB of each color so we can calculate distance later for confidence
    for features, label in zip(X, y):
        dataset_dict[label] = features

    # Linear kernel — fast and accurate for simple RGB data
    svm_model = SVC(kernel='linear')
    svm_model.fit(X, y)


def predict_svm(rgb_tuple):
    """Returns prediction and confidence from SVM."""
    global svm_model, dataset_dict
    if svm_model is None:
        train_svm()

    input_data      = np.array([rgb_tuple])
    predicted_color = svm_model.predict(input_data)[0]

    # SVM does not output probability for single samples, so we calculate
    # confidence using Euclidean distance from the predicted color's actual RGB.
    actual_rgb = dataset_dict[predicted_color]
    distance   = np.linalg.norm(input_data[0] - actual_rgb)
    confidence = max(0.0, 100.0 - (distance / 4.41))

    return {
        "color_name": str(predicted_color),
        "confidence": round(float(confidence), 1),
        "algorithm":  "SVM"
    }


# =============================================================
#  Testing Block
# =============================================================
if __name__ == "__main__":
    print("[INFO] Testing AI models...\n")

    test_rgb = (250, 10, 10)   # Close to Candy Apple Red
    print(f"Input RGB: {test_rgb}\n")

    knn_result = predict_knn(test_rgb)
    print(f"KNN Result: {knn_result}")

    svm_result = predict_svm(test_rgb)
    print(f"SVM Result: {svm_result}")
