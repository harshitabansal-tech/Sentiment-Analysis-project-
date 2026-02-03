# Sentiment Analysis Web App (Streamlit + NLTK + TF‑IDF + Logistic Regression)

A clean, resume‑worthy NLP mini‑project:

- **Input sentiment analysis** for short/long text (reviews, social posts)
- **Batch CSV upload** (predict sentiment + confidence)
- **Model**: TF‑IDF (uni/bi‑grams) + **Logistic Regression**
- **Preprocessing**: NLTK tokenization + lemmatization + stopword removal
- **Visuals**: sentiment distribution + word cloud

---

## Project structure

```
.
├── main.py
├── requirements.txt
├── README.md
├── data/
│   ├── amazon_reviews_sample.csv
│   └── amazon_reviews.csv              # optional (place your full dataset here)
├── models/
│   └── sentiment_logreg.joblib         # created after first run / retrain
├── notebooks/
│   └── sentiment_training.ipynb
└── scripts/
    └── download_dataset.py
```

---

## Dataset

This repo includes a small offline sample dataset:

- `data/amazon_reviews_sample.csv` with columns:
  - `reviewText` (text)
  - `overall` (1–5 rating)

To use a larger dataset, place it at:

- `data/amazon_reviews.csv`

The app will automatically use `amazon_reviews.csv` if it exists.

### Label mapping (important)

If your dataset includes a star rating (`overall`, `Score`, etc.), labels are created like:

- **1–2** → `negative`
- **3** → `neutral`
- **4–5** → `positive`

If your dataset includes a `sentiment` column, the app uses it directly (`negative`/`neutral`/`positive`).

---

## Local setup & run

Create a virtual environment (recommended), install dependencies, and start Streamlit:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run main.py
```

Open the local URL Streamlit prints (usually `http://localhost:8501`).

---

## Using the app

- **Single text**: paste a review/social post → click **Analyze** → see sentiment + confidence + per‑class probabilities
- **Batch CSV**: upload a CSV → the app auto-detects the text column (or you can choose one) → shows predictions in a table

---

## Model notes (accuracy target)

TF‑IDF + Logistic Regression is a strong baseline for review sentiment.
On a clean, sufficiently large labeled dataset (e.g., 10k Amazon reviews labeled by star rating),
it commonly lands in the **~80–90%** accuracy range.

Your exact accuracy will depend on:

- dataset domain (books vs electronics vs apps)
- noise and missing values
- label quality (rating → sentiment is imperfect, especially for “3 stars”)

---

## Deployment

### Option A: Streamlit Community Cloud (recommended)

1. Push this repo to GitHub (public or private).
2. Go to Streamlit Community Cloud and create a new app:
   - **Repository**: your repo
   - **Branch**: `main`
   - **Main file path**: `main.py`
3. Deploy.

If the app needs NLTK corpora, `main.py` downloads them at runtime (best effort).  
If your environment blocks downloads, you can vendor NLTK data separately.

### Option B: Heroku (simple path)

Heroku deployments vary by stack; a common approach is:

1. Add a `Procfile`:
   - `web: streamlit run main.py --server.port=$PORT --server.address=0.0.0.0`
2. Ensure `requirements.txt` is present (it is).
3. Deploy via Heroku CLI / GitHub integration.

Note: Heroku’s free tier is frequently unavailable/limited depending on your account and time; Streamlit Cloud is usually simpler.

---

## Resume bullets (copy/paste)

- Built a **Streamlit** sentiment analysis web app with **batch CSV scoring**, confidence estimates, and interactive visualizations.
- Trained an **NLP classifier (TF‑IDF + Logistic Regression)** with **NLTK** preprocessing, achieving strong baseline accuracy on 10k review samples.
- Implemented robust data cleaning (missing values, normalization) and production‑friendly inference (caching, guardrails for empty/long inputs).


