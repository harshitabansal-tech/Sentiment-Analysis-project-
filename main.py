from __future__ import annotations

import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from wordcloud import WordCloud


APP_TITLE = "Sentiment Analysis (LogReg + TF‑IDF)"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DEFAULT_DATASET_PATHS = [
    DATA_DIR / "amazon_reviews.csv",  # user-provided larger dataset (optional)
    DATA_DIR / "amazon_reviews_sample.csv",  # shipped offline sample
]

MODEL_PATH = MODELS_DIR / "sentiment_logreg.joblib"


@dataclass(frozen=True)
class TrainArtifacts:
    vectorizer: TfidfVectorizer
    model: LogisticRegression
    label_to_id: Dict[str, int]
    id_to_label: Dict[int, str]
    metrics: Dict[str, float]


def _safe_nltk_setup() -> None:
    """
    Best-effort NLTK downloads.
    Streamlit Cloud often needs these at runtime; local runs usually do too.
    """
    import nltk

    packages = ["punkt", "stopwords", "wordnet", "omw-1.4"]
    for pkg in packages:
        try:
            nltk.data.find(pkg)
        except Exception:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                # If downloads are blocked, we still run with a minimal fallback.
                pass


def _get_stopwords() -> set:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        # Minimal fallback to keep the app functional without NLTK data downloads.
        return {
            "the",
            "a",
            "an",
            "and",
            "or",
            "is",
            "are",
            "was",
            "were",
            "to",
            "of",
            "in",
            "it",
            "this",
            "that",
            "for",
            "on",
            "with",
            "as",
        }


def preprocess_text(text: str) -> str:
    """
    Clean + normalize text using:
    - lowercasing
    - URL/user/hashtag cleanup
    - punctuation removal
    - tokenization + lemmatization (NLTK when available)
    - stopword removal
    """
    if not isinstance(text, str):
        return ""

    text = text.strip()
    if not text:
        return ""

    # Keep app responsive for extremely long inputs.
    if len(text) > 20_000:
        text = text[:20_000]

    text = text.lower()
    text = re.sub(r"http\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"#[A-Za-z0-9_]+", " ", text)

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\\s+", " ", text).strip()

    stop_words = _get_stopwords()

    # Tokenize + lemmatize if possible.
    try:
        from nltk import word_tokenize
        from nltk.stem import WordNetLemmatizer

        lemmatizer = WordNetLemmatizer()
        tokens = word_tokenize(text)
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    except Exception:
        tokens = text.split()

    tokens = [t for t in tokens if t and t not in stop_words and not t.isdigit()]
    return " ".join(tokens)


def _find_text_column(df: pd.DataFrame) -> str:
    candidates = [
        "reviewText",
        "text",
        "Text",
        "content",
        "review_body",
        "review",
        "comment",
        "body",
        "sentence",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    # Otherwise: pick the first object column with enough non-null content.
    obj_cols = [c for c in df.columns if df[c].dtype == "object"]
    if not obj_cols:
        raise ValueError("No text column found. Please upload a CSV with a text column.")

    best = max(obj_cols, key=lambda c: df[c].astype(str).str.len().fillna(0).mean())
    return best


def _coerce_sentiment_labels(df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Returns labels in {'negative','neutral','positive'} if we can infer them.
    Preference order:
    1) sentiment column (pos/neg/neutral)
    2) star rating column: overall / Score (1-5)
    """
    if "sentiment" in df.columns:
        s = df["sentiment"].astype(str).str.lower().str.strip()
        s = s.replace(
            {
                "pos": "positive",
                "neg": "negative",
                "neu": "neutral",
                "0": "negative",
                "1": "neutral",
                "2": "positive",
            }
        )
        allowed = {"negative", "neutral", "positive"}
        s = s.where(s.isin(allowed))
        if s.notna().sum() > 0:
            return s

    for col in ["overall", "Score", "score", "rating", "stars"]:
        if col in df.columns:
            ratings = pd.to_numeric(df[col], errors="coerce")

            def to_label(x: float) -> Optional[str]:
                if pd.isna(x):
                    return None
                if x <= 2:
                    return "negative"
                if x == 3:
                    return "neutral"
                return "positive"

            labels = ratings.map(to_label)
            if labels.notna().sum() > 0:
                return labels

    return None


def load_dataset() -> Tuple[pd.DataFrame, str]:
    """
    Loads the first existing dataset path from DEFAULT_DATASET_PATHS.
    Returns (df, source_path_str).
    """
    for p in DEFAULT_DATASET_PATHS:
        if p.exists():
            df = pd.read_csv(p)
            return df, str(p)
    raise FileNotFoundError(
        "No dataset found. Put a CSV in data/amazon_reviews.csv or use the included "
        "data/amazon_reviews_sample.csv."
    )


def clean_dataset(df: pd.DataFrame, max_rows: int = 10_000) -> Tuple[pd.DataFrame, str, pd.Series]:
    df = df.copy()
    text_col = _find_text_column(df)

    # Drop missing/empty text
    df[text_col] = df[text_col].astype(str)
    df = df[df[text_col].str.strip().ne("")]
    df = df.dropna(subset=[text_col])

    labels = _coerce_sentiment_labels(df)
    if labels is None:
        raise ValueError(
            "Could not infer sentiment labels. Provide a 'sentiment' column or a rating "
            "column like 'overall' (1-5)."
        )

    df = df.assign(sentiment=labels)
    df = df.dropna(subset=["sentiment"])

    # Subsample for speed
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    df = df.reset_index(drop=True)
    return df, text_col, df["sentiment"]


def train_model(df: pd.DataFrame, text_col: str) -> TrainArtifacts:
    """
    Train a simple TF-IDF + Logistic Regression classifier.
    Targets: negative / neutral / positive
    """
    label_order = ["negative", "neutral", "positive"]
    label_to_id = {l: i for i, l in enumerate(label_order)}
    id_to_label = {i: l for l, i in label_to_id.items()}

    X_raw = df[text_col].astype(str).tolist()
    y = df["sentiment"].map(label_to_id).astype(int).values

    X_clean = [preprocess_text(t) for t in X_raw]

    X_train, X_test, y_train, y_test = train_test_split(
        X_clean,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None,
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        max_features=50_000,
    )
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)

    model = LogisticRegression(
        max_iter=2000,
        n_jobs=None,  # keeps compatibility on environments where n_jobs isn't supported
        class_weight="balanced",
        multi_class="auto",
    )
    model.fit(Xtr, y_train)

    y_pred = model.predict(Xte)
    acc = float(accuracy_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred, average="weighted"))

    metrics = {"accuracy": acc, "weighted_f1": f1, "n_train": float(len(X_train)), "n_test": float(len(X_test))}
    return TrainArtifacts(vectorizer=vectorizer, model=model, label_to_id=label_to_id, id_to_label=id_to_label, metrics=metrics)


def save_artifacts(artifacts: TrainArtifacts) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "vectorizer": artifacts.vectorizer,
        "model": artifacts.model,
        "label_to_id": artifacts.label_to_id,
        "id_to_label": artifacts.id_to_label,
        "metrics": artifacts.metrics,
    }
    with MODEL_PATH.open("wb") as f:
        pickle.dump(data, f)


def load_artifacts() -> Optional[TrainArtifacts]:
    if not MODEL_PATH.exists():
        return None
    with MODEL_PATH.open("rb") as f:
        obj = pickle.load(f)
    return TrainArtifacts(
        vectorizer=obj["vectorizer"],
        model=obj["model"],
        label_to_id=obj["label_to_id"],
        id_to_label=obj["id_to_label"],
        metrics=obj.get("metrics", {}),
    )


def predict_sentiment(artifacts: TrainArtifacts, text: str) -> Tuple[str, float, Dict[str, float]]:
    cleaned = preprocess_text(text)
    if not cleaned:
        return "neutral", 0.0, {"negative": 0.0, "neutral": 0.0, "positive": 0.0}

    X = artifacts.vectorizer.transform([cleaned])
    proba = artifacts.model.predict_proba(X)[0]
    pred_id = int(np.argmax(proba))
    pred_label = artifacts.id_to_label[pred_id]

    probs = {artifacts.id_to_label[i]: float(proba[i]) for i in range(len(proba))}
    confidence = float(proba[pred_id])
    return pred_label, confidence, probs


def _plot_sentiment_distribution(labels: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 3.5))
    order = ["negative", "neutral", "positive"]
    counts = labels.value_counts().reindex(order).fillna(0).astype(int)
    sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="viridis")
    ax.set_title("Sentiment distribution (training sample)")
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + max(counts.values) * 0.02 + 0.5, str(int(v)), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def _plot_wordcloud(texts: List[str]) -> plt.Figure:
    joined = " ".join([t for t in texts if isinstance(t, str) and t.strip()])
    joined = preprocess_text(joined)
    wc = WordCloud(width=900, height=450, background_color="white", collocations=False).generate(joined or "no data")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Word cloud (cleaned text)")
    fig.tight_layout()
    return fig


@st.cache_resource(show_spinner=False)
def get_or_train_cached(max_rows: int) -> Tuple[TrainArtifacts, pd.DataFrame, str, str]:
    """
    Returns (artifacts, cleaned_df, dataset_path, text_col).
    Cached to keep Streamlit snappy.
    """
    _safe_nltk_setup()

    df_raw, path = load_dataset()
    df, text_col, _ = clean_dataset(df_raw, max_rows=max_rows)

    artifacts = load_artifacts()
    # If model was trained with very different settings, user can retrain.
    if artifacts is None:
        artifacts = train_model(df, text_col)
        save_artifacts(artifacts)

    return artifacts, df, path, text_col


def _render_header() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide")
    st.title(APP_TITLE)
    st.caption("A resume-ready mini project: NLTK cleaning → TF‑IDF → Logistic Regression, with Streamlit UI + batch mode.")


def _sentiment_badge(label: str) -> str:
    if label == "positive":
        return "Positive"
    if label == "negative":
        return "Negative"
    return "Neutral"


def main() -> None:
    _render_header()

    with st.sidebar:
        st.subheader("Model & data")
        max_rows = st.slider("Training rows (speed vs accuracy)", min_value=1000, max_value=10000, value=10000, step=1000)
        retrain = st.button("Retrain model (rebuild TF‑IDF + LogReg)")
        st.divider()
        st.subheader("Batch analysis")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])

    # Load/train
    with st.spinner("Loading data + preparing model..."):
        artifacts, df, dataset_path, text_col = get_or_train_cached(max_rows=max_rows)

    if retrain:
        with st.spinner("Retraining..."):
            artifacts = train_model(df, text_col)
            save_artifacts(artifacts)
            # Reset cache so app reflects fresh metrics quickly
            get_or_train_cached.clear()
        st.success("Model retrained and saved to models/sentiment_logreg.joblib")
        st.rerun()

    # Top metrics and dataset info
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", Path(dataset_path).name)
    c2.metric("Rows used", f"{len(df):,}")
    c3.metric("Accuracy", f"{artifacts.metrics.get('accuracy', 0.0)*100:.1f}%")
    c4.metric("Weighted F1", f"{artifacts.metrics.get('weighted_f1', 0.0)*100:.1f}%")

    st.divider()

    left, right = st.columns([1.2, 1.0])

    with left:
        st.subheader("Analyze a single text")
        demo_texts = [
            "This is the best purchase I've made this year. Highly recommended!",
            "It arrived broken and customer support never replied. Waste of money.",
            "It's fine. Nothing special, but it works.",
        ]
        demo_choice = st.selectbox("Or pick a demo example", options=["(type my own)"] + demo_texts)

        default_text = "" if demo_choice == "(type my own)" else demo_choice
        user_text = st.text_area(
            "Paste a social post / review",
            value=default_text,
            height=140,
            placeholder="Type something like: 'Love the camera quality but battery life is disappointing.'",
        )

        analyze = st.button("Analyze", type="primary")

        if analyze:
            if not user_text.strip():
                st.warning("Please enter some text (empty inputs can’t be analyzed).")
            else:
                label, conf, probs = predict_sentiment(artifacts, user_text)
                st.markdown(f"### Result: **{_sentiment_badge(label)}**")
                st.progress(min(max(conf, 0.0), 1.0), text=f"Confidence: {conf:.2f}")
                st.write("Class probabilities:")
                st.dataframe(pd.DataFrame([probs]).style.format("{:.3f}"), use_container_width=True)

    with right:
        st.subheader("Quick visuals (from training sample)")
        fig1 = _plot_sentiment_distribution(df["sentiment"])
        st.pyplot(fig1, clear_figure=True)

        # Wordcloud on a small slice for speed
        fig2 = _plot_wordcloud(df[text_col].astype(str).head(1500).tolist())
        st.pyplot(fig2, clear_figure=True)

    st.divider()

    st.subheader("Batch analysis (CSV upload)")
    st.caption("Upload a CSV and we’ll detect a text column automatically (or you can choose one).")

    if uploaded is None:
        st.info("No file uploaded. Tip: export a CSV with a column like `reviewText` or `text`.")
        st.write("Sample of the included dataset:")
        st.dataframe(df[[text_col, "sentiment"]].head(10), use_container_width=True)
    else:
        try:
            up_df = pd.read_csv(uploaded)
            up_text_col = _find_text_column(up_df)
            chosen_col = st.selectbox("Text column", options=list(up_df.columns), index=list(up_df.columns).index(up_text_col))

            # Guardrails: empty column
            texts = up_df[chosen_col].astype(str).fillna("").tolist()
            outputs = [predict_sentiment(artifacts, t) for t in texts]
            up_df = up_df.copy()
            up_df["predicted_sentiment"] = [o[0] for o in outputs]
            up_df["confidence"] = [o[1] for o in outputs]
            st.dataframe(up_df.head(50), use_container_width=True)

            # Summary
            counts = up_df["predicted_sentiment"].value_counts().reindex(["negative", "neutral", "positive"]).fillna(0).astype(int)
            st.write("Prediction summary:")
            st.dataframe(counts.rename("count").to_frame(), use_container_width=True)
        except Exception as e:
            st.error(f"Could not process uploaded CSV: {e}")

    st.divider()

    with st.expander("How labels are created (important)"):
        st.markdown(
            """
If your dataset provides **star ratings** (e.g. `overall` 1–5), we map them to sentiment:

- **1–2** → negative  
- **3** → neutral  
- **4–5** → positive

If your dataset provides a `sentiment` column, we use that instead (expects `negative`/`neutral`/`positive`).
            """.strip()
        )

    with st.expander("Notes on accuracy"):
        st.markdown(
            """
Accuracy depends heavily on dataset cleanliness, label quality, and domain.
With 10k labeled samples, TF‑IDF + Logistic Regression often reaches **~80–90%** on well‑behaved review datasets.
            """.strip()
        )


if __name__ == "__main__":
    main()


