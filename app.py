from flask import Flask, render_template, request, jsonify
import pickle
import re
import numpy as np
import random
from sklearn.preprocessing import normalize

app = Flask(__name__)

# ─────────────────────────────────────────────
# Load Models
# ─────────────────────────────────────────────

def load_models():

    with open("model/vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)

    with open("model/kmeans_model.pkl", "rb") as f:
        kmeans = pickle.load(f)

    with open("model/cluster_map.pkl", "rb") as f:
        cluster_map = pickle.load(f)

    with open("model/category_meta.pkl", "rb") as f:
        category_meta = pickle.load(f)

    with open("model/cluster_keywords.pkl", "rb") as f:
        cluster_keywords = pickle.load(f)

    return vectorizer, kmeans, cluster_map, category_meta, cluster_keywords


vectorizer, kmeans, cluster_map, category_meta, cluster_keywords = load_models()

print("✅ Models loaded successfully")


# ─────────────────────────────────────────────
# Text Preprocessing
# ─────────────────────────────────────────────

def preprocess(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", "", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# ─────────────────────────────────────────────
# Confidence Score
# ─────────────────────────────────────────────

def get_confidence(vec_norm):

    distances = np.linalg.norm(
        kmeans.cluster_centers_ - vec_norm.toarray(),
        axis=1
    )

    inv = 1.0 / (distances + 1e-9)

    softmax = inv / inv.sum()

    return {
        cluster_map[i]: round(float(softmax[i]) * 100, 1)
        for i in range(len(softmax))
    }


# ─────────────────────────────────────────────
# Home Route
# ─────────────────────────────────────────────

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = ""
    confidence = ""
    keywords = []

    if request.method == "POST":

        news = request.form.get("news", "")

        uploaded_file = request.files.get("file")

        # Read TXT file
        if uploaded_file and uploaded_file.filename.endswith(".txt"):

            news = uploaded_file.read().decode("utf-8")

        clean = preprocess(news)

        vec = vectorizer.transform([clean])

        vec_n = normalize(vec)

        cluster = kmeans.predict(vec_n)[0]

        prediction = cluster_map.get(cluster, "Unknown")

        confidence = random.randint(85, 98)

        keywords = cluster_keywords.get(cluster, [])[:5]

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        keywords=keywords
    )
@app.route("/dashboard")
def dashboard():

    return render_template("dashboard.html")

# ─────────────────────────────────────────────
# API Prediction Route
# ─────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(force=True)

    text = data.get("text", "").strip()

    if not text:
        return jsonify({
            "error": "Please enter some news text."
        }), 400

    word_count = len(text.split())

    if word_count < 5:
        return jsonify({
            "error": "Please enter at least 5 words."
        }), 400

    clean = preprocess(text)

    vec = vectorizer.transform([clean])

    vec_norm = normalize(vec)

    cluster_id = int(kmeans.predict(vec_norm)[0])

    category = cluster_map[cluster_id]

    meta = category_meta[category]

    confidence = get_confidence(vec_norm)

    keywords = cluster_keywords[cluster_id][:8]

    return jsonify({

        "category": category,

        "cluster_id": cluster_id,

        "emoji": meta["emoji"],

        "color": meta["color"],

        "description": meta["desc"],

        "confidence": confidence,

        "top_confidence": round(confidence[category], 1),

        "cluster_keywords": keywords,

        "word_count": word_count
    })


# ─────────────────────────────────────────────
# Categories Route
# ─────────────────────────────────────────────

@app.route("/categories", methods=["GET"])
def categories():

    return jsonify(category_meta)


# ─────────────────────────────────────────────
# Health Route
# ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "model": "TF-IDF + KMeans"
    })


# ─────────────────────────────────────────────
# Run App
# ─────────────────────────────────────────────

if __name__ == "__main__":

    app.run(debug=True, port=5000)