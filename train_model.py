"""
Model Training Script — TF-IDF Vectorizer + KMeans Clustering
with MLflow Tracking
"""

import pandas as pd
import pickle
import os
import re
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.metrics import silhouette_score
from collections import Counter

# ─────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────

df = pd.read_csv("news.csv")
print(f"📄 Loaded {len(df)} articles | Categories: {df['category'].unique()}")

# ─────────────────────────────────────────────
# 2. Text Preprocessing
# ─────────────────────────────────────────────

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(preprocess)

print("✅ Text preprocessing complete")

# ─────────────────────────────────────────────
# 3. TF-IDF Vectorization
# ─────────────────────────────────────────────

vectorizer = TfidfVectorizer(
    max_features=3000,
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X = vectorizer.fit_transform(df["clean_text"])
X_norm = normalize(X)

print(f"✅ TF-IDF matrix shape: {X.shape}")

# ─────────────────────────────────────────────
# 4. MLflow + KMeans Training
# ─────────────────────────────────────────────

NUM_CLUSTERS = 5
import os
import mlflow

# MLflow configuration
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("News_Clustering")

with mlflow.start_run():

    # Parameters
    mlflow.log_param("n_clusters", NUM_CLUSTERS)
    mlflow.log_param("max_features", 3000)
    mlflow.log_param("ngram_range", "(1,2)")
    mlflow.log_param("min_df", 2)

    # Model
    kmeans = KMeans(
        n_clusters=NUM_CLUSTERS,
        random_state=42,
        n_init=20,
        max_iter=500,
        algorithm="lloyd"
    )

    cluster_labels = kmeans.fit_predict(X_norm)

    df["cluster"] = cluster_labels

    print(f"✅ KMeans fitted | Inertia: {kmeans.inertia_:.2f}")

    # Metrics
    sil_score = silhouette_score(
        X_norm,
        cluster_labels,
        sample_size=min(500, len(df))
    )

    print(f"✅ Silhouette Score: {sil_score:.4f}")

    mlflow.log_metric("silhouette_score", sil_score)
    mlflow.log_metric("inertia", float(kmeans.inertia_))

    # Cluster Distribution Plot
    cluster_counts = Counter(cluster_labels)

    plt.figure(figsize=(8, 5))
    plt.bar(cluster_counts.keys(), cluster_counts.values())
    plt.title("Cluster Distribution")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Articles")

    plt.savefig("cluster_distribution.png")
    plt.close()

    mlflow.log_artifact("cluster_distribution.png")

    # Save MLflow Model
    mlflow.sklearn.log_model(
        sk_model=kmeans,
        artifact_path="kmeans_model"
    )

# ─────────────────────────────────────────────
# 5. Cluster Analysis
# ─────────────────────────────────────────────

feature_names = vectorizer.get_feature_names_out()

print("\n📊 Top keywords per cluster:")

cluster_keywords = {}

for cid in range(NUM_CLUSTERS):

    centre = kmeans.cluster_centers_[cid]

    top_indices = centre.argsort()[::-1][:12]

    keywords = [feature_names[i] for i in top_indices]

    cluster_keywords[cid] = keywords

    print(f"Cluster {cid}: {', '.join(keywords[:8])}")

# ─────────────────────────────────────────────
# 6. Cluster → Category Mapping
# ─────────────────────────────────────────────

cluster_to_category = {}

for cid in range(NUM_CLUSTERS):

    mask = df["cluster"] == cid

    if len(df.loc[mask]) > 0:

        majority = df.loc[mask, "category"].mode()[0]

        cluster_to_category[cid] = majority

print("\n🗂️ Cluster Mapping:")
print(cluster_to_category)

# ─────────────────────────────────────────────
# 7. Category Metadata
# ─────────────────────────────────────────────

category_meta = {
    "Sports": {
        "emoji": "⚽",
        "color": "#22c55e",
        "desc": "Athletic events, games & tournaments"
    },
    "Technology": {
        "emoji": "💻",
        "color": "#3b82f6",
        "desc": "Tech, AI, gadgets & innovation"
    },
    "Politics": {
        "emoji": "🏛️",
        "color": "#f59e0b",
        "desc": "Government, policy & world affairs"
    },
    "Health": {
        "emoji": "🏥",
        "color": "#ec4899",
        "desc": "Medicine, wellness & public health"
    },
    "Business": {
        "emoji": "📈",
        "color": "#a855f7",
        "desc": "Finance, markets & economy"
    }
}

# ─────────────────────────────────────────────
# 8. Save Model Files
# ─────────────────────────────────────────────

os.makedirs("model", exist_ok=True)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

with open("model/kmeans_model.pkl", "wb") as f:
    pickle.dump(kmeans, f)

with open("model/cluster_map.pkl", "wb") as f:
    pickle.dump(cluster_to_category, f)

with open("model/category_meta.pkl", "wb") as f:
    pickle.dump(category_meta, f)

with open("model/cluster_keywords.pkl", "wb") as f:
    pickle.dump(cluster_keywords, f)

print("\n✅ All model artifacts saved")

# ─────────────────────────────────────────────
# 9. Prediction Test
# ─────────────────────────────────────────────

def predict_category(text):

    clean = preprocess(text)

    vec = vectorizer.transform([clean])

    vec = normalize(vec)

    cid = kmeans.predict(vec)[0]

    return cluster_to_category[cid]

tests = [
    "The football team won the championship match.",
    "Apple released a new AI-powered iPhone model.",
    "Parliament passed the new healthcare reform bill.",
    "Scientists discovered a new vaccine for malaria.",
    "Stock market reached record highs this quarter."
]

print("\n🔍 Sanity Checks:")

for text in tests:
    print(f"[{predict_category(text)}] {text}")

print("\n🎉 Training completed successfully!")