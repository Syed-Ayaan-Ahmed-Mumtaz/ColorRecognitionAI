#  Color Recognition AI — kmeans_module.py
import numpy as np
import pandas as pd
import warnings
from sklearn.cluster import KMeans

warnings.filterwarnings('ignore')


#  Global state — model trains only once
kmeans_model    = None   # The trained KMeans object
cluster_labels  = None   # cluster index  →  color name string
cluster_centers = None   # cluster index  →  RGB center (numpy array)


#  DATA LOADING
def load_and_prepare_data(csv_path="colors.csv"):
    """Loads RGB data and color names from the CSV file."""
    data = pd.read_csv(csv_path)
    X    = data[['Red', 'Green', 'Blue']].values
    y    = data['Color Name'].values
    return X, y

#  TRAINING
def train_kmeans(csv_path="colors.csv"):
    global kmeans_model, cluster_labels, cluster_centers

    X, y = load_and_prepare_data(csv_path)

    n_clusters = min(len(np.unique(y)), 64)

    kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans_model.fit(X)

    cluster_centers = kmeans_model.cluster_centers_   # shape: (n_clusters, 3)

    # Map each cluster center to the nearest named color in the dataset
    cluster_labels = []
    for center in cluster_centers:
        # Euclidean distance from this center to every dataset point
        distances   = np.linalg.norm(X - center, axis=1)
        nearest_idx = np.argmin(distances)
        cluster_labels.append(y[nearest_idx])

    cluster_labels = np.array(cluster_labels)

    print(f"[KMeans] Training complete — {n_clusters} clusters formed.")

#  PREDICTION

def predict_kmeans(rgb_tuple):
    global kmeans_model, cluster_labels, cluster_centers

    # Lazy training — train on first call if not already trained
    if kmeans_model is None:
        train_kmeans()

    input_arr = np.array([rgb_tuple])   # shape (1, 3)

    # Find the nearest cluster
    cluster_idx     = kmeans_model.predict(input_arr)[0]
    predicted_color = cluster_labels[cluster_idx]

    # Confidence: derived from Euclidean distance to the cluster center.
    # Max possible RGB distance is ~441 (diagonal of the 255-cube).
    center     = cluster_centers[cluster_idx]
    distance   = np.linalg.norm(input_arr[0] - center)
    confidence = max(0.0, 100.0 - (distance / 4.41))

    return {
        "color_name": str(predicted_color),
        "confidence": round(float(confidence), 1),
        "algorithm":  "K-Means"
    }