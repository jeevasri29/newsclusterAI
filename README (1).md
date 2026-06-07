# 📰 NewsCluster AI — Unsupervised NLP Web App

> Classify news articles into topic clusters using **TF-IDF** vectorisation + **K-Means** clustering — no labelled training data required.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Flask](https://img.shields.io/badge/Flask-3.0-green)
![sklearn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![ML](https://img.shields.io/badge/ML-Unsupervised-purple)

---

## 🚀 Quick Start (3 commands)

```bash
git clone <your-repo-url>
cd news_clustering_app
bash setup.sh          # creates venv, installs deps, trains model, starts server
```

Then open **http://localhost:5000** in your browser.

---

## 📁 Folder Structure

```
news_clustering_app/
│
├── app.py                    ← Flask backend (routes + prediction logic)
├── requirements.txt          ← Python dependencies
├── setup.sh                  ← One-command setup script
│
├── dataset/
│   ├── create_dataset.py     ← Generates synthetic news CSV (130 articles)
│   └── news_dataset.csv      ← Created after running create_dataset.py
│
├── model/
│   ├── train_model.py        ← TF-IDF + KMeans training + saves artifacts
│   ├── vectorizer.pkl        ← Saved TF-IDF vectorizer
│   ├── kmeans_model.pkl      ← Saved KMeans model
│   ├── cluster_map.pkl       ← Cluster ID → category name mapping
│   ├── category_meta.pkl     ← Emoji, colour, descriptions per category
│   └── cluster_keywords.pkl  ← Top keywords per cluster
│
├── templates/
│   └── index.html            ← Main HTML page (Jinja2 template)
│
└── static/
    ├── css/
    │   └── style.css         ← Full UI stylesheet
    └── js/
        └── main.js           ← Frontend JS (API calls, result rendering)
```

---

## 🧠 How It Works

### Step 1 — Dataset
130 synthetic news articles across 5 categories:
- ⚽ **Sports** (30 articles)
- 💻 **Technology** (30 articles)
- 🏛️ **Politics** (30 articles)
- 🏥 **Health** (20 articles)
- 📈 **Business** (20 articles)

### Step 2 — Text Preprocessing
```python
text.lower()                      # "Apple AI" → "apple ai"
re.sub(r"[^a-z\s]", "", text)    # remove punctuation/numbers
re.sub(r"\s+", " ", text)        # collapse whitespace
```

### Step 3 — TF-IDF Vectorisation
```python
vectorizer = TfidfVectorizer(
    max_features=3000,
    stop_words="english",
    ngram_range=(1, 2),     # unigrams + bigrams
    min_df=2,
    sublinear_tf=True,
)
X = vectorizer.fit_transform(texts)
```

**TF-IDF Formula:**
```
TF(t, d)    = count of term t in document d / total terms in d
IDF(t)      = log( N / df(t) )          [N = total docs, df = docs containing t]
TF-IDF(t,d) = TF(t,d) × IDF(t)
```

### Step 4 — K-Means Clustering
```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=20)
labels = kmeans.fit_predict(normalize(X))
```

The algorithm:
1. Randomly place 5 centroids in vector space
2. Assign each document to the nearest centroid
3. Move each centroid to the mean of its documents
4. Repeat until convergence

### Step 5 — Cluster Mapping
Clusters (0–4) are mapped to category names using majority-vote of ground-truth labels (only for labelling purposes — the model itself is fully unsupervised).

---

## 🔌 API Reference

### `POST /predict`
```json
// Request
{ "text": "Apple unveiled the new iPhone with AI chips..." }

// Response
{
  "category": "Technology",
  "cluster_id": 2,
  "emoji": "💻",
  "color": "#3b82f6",
  "description": "Tech, AI, gadgets & innovation",
  "confidence": { "Technology": 68.4, "Business": 12.1, ... },
  "top_confidence": 68.4,
  "article_keywords": [
    { "word": "iphone", "score": 0.4821 },
    ...
  ],
  "word_count": 18
}
```

### `GET /categories`
Returns all category metadata (emoji, color, description).

### `GET /health`
Health check endpoint.

---

## 📈 Advanced Improvements

### 1. Better Vectorisation
```python
# Use sentence embeddings instead of TF-IDF
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts)
```

### 2. Optimal K Selection
```python
# Elbow method
inertias = []
for k in range(2, 10):
    km = KMeans(n_clusters=k, random_state=42)
    km.fit(X)
    inertias.append(km.inertia_)
# Plot inertias and look for the "elbow"
```

### 3. Better Clustering
```python
# DBSCAN — no need to specify K
from sklearn.cluster import DBSCAN
db = DBSCAN(eps=0.5, min_samples=3)

# Gaussian Mixture Models — soft assignments
from sklearn.mixture import GaussianMixture
gmm = GaussianMixture(n_components=5)
probs = gmm.predict_proba(X)   # true probabilities!
```

### 4. Topic Modelling
```python
# LDA for interpretable topics
from sklearn.decomposition import LatentDirichletAllocation
lda = LatentDirichletAllocation(n_components=5, random_state=42)
lda.fit(X)
```

### 5. Real Data
- [NLTK Reuters corpus](https://www.nltk.org/book/ch02.html)
- [20 Newsgroups dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset)
- [BBC News dataset on Kaggle](https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive)

### 6. Deployment
```bash
# Gunicorn production server
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:8000 app:app

# Docker
FROM python:3.11-slim
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
CMD ["gunicorn", "-b", "0.0.0.0:8000", "app:app"]
```

---

## 🎓 Key Concepts

| Concept | What it does |
|---------|-------------|
| **TF-IDF** | Converts text to numeric vectors; rare+frequent words score high |
| **K-Means** | Groups documents by minimising distance to cluster centroids |
| **Unsupervised Learning** | Discovers patterns with no labels — only raw text |
| **Silhouette Score** | Measures cluster separation quality (-1 to +1) |
| **L2 Normalisation** | Makes document length irrelevant; only word distribution matters |

---

## 💼 LinkedIn Post Template

> Just built an **end-to-end NLP + Unsupervised ML web app** using Python & Flask!
>
> 🧠 Tech: TF-IDF vectorisation + K-Means clustering (scikit-learn)
> 🌐 Stack: Python · Flask · Vanilla JS · CSS
> 📰 Task: Automatically classifying news articles into Sports / Tech / Politics / Health / Business — with ZERO labelled training data
>
> This project demonstrates unsupervised learning in action — the model discovers topic clusters entirely from text patterns.
>
> #Python #MachineLearning #NLP #Flask #DataScience #UnsupervisedLearning

---

*Made with 🧠 + ☕ — NewsCluster AI*
