# COVID-19 Tweet Sentiment Analyzer
# Streamlit UI - NLP Group Project (Fawwaz)
# compares TF-IDF + Logistic Regression vs fine-tuned DistilBERT

import os
import re
import json
import zipfile

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# file paths
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
MODEL_ZIP      = os.path.join(BASE_DIR, "iqmal", "DistilBERT Corona Sentiment.zip")
MODEL_DIR      = os.path.join(BASE_DIR, "distilbert_corona_sentiment")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
TEST_CSV       = os.path.join(MODEL_DIR, "test_preprocessed.csv")

# emoji and color for each sentiment label
LABEL_EMOJI = {
    "Extremely Negative": "😡",
    "Negative":           "😞",
    "Neutral":            "😐",
    "Positive":           "😊",
    "Extremely Positive": "🤩",
}
LABEL_COLOR = {
    "Extremely Negative": "#c62828",
    "Negative":           "#ef6c00",
    "Neutral":            "#546e7a",
    "Positive":           "#2e7d32",
    "Extremely Positive": "#1b5e20",
}
LABEL_ORDER = [
    "Extremely Negative", "Negative", "Neutral", "Positive", "Extremely Positive"
]


# preprocessing

def preprocess_bert(text: str) -> str:
    # light cleaning only, bert handles the rest
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^\x00-\x7F]+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_baseline(text: str) -> str:
    # heavier cleaning for tfidf - remove stopwords and lemmatize
    import string
    try:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        stop_words = set(stopwords.words("english"))
        lem = WordNetLemmatizer()
    except Exception:
        stop_words = set()
        lem = None

    text = preprocess_bert(text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words]
    if lem:
        tokens = [lem.lemmatize(t) for t in tokens]
    return " ".join(tokens)


# model loading - cached so we don't reload on every button click

@st.cache_resource(show_spinner="Extracting model files…")
def extract_model():
    if not os.path.isdir(MODEL_DIR):
        with zipfile.ZipFile(MODEL_ZIP, "r") as z:
            z.extractall(BASE_DIR)


@st.cache_resource(show_spinner="Loading DistilBERT model…")
def load_distilbert():
    extract_model()
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    label_map = {int(k): v for k, v in label_map.items()}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()
    model.to(device)
    return tokenizer, model, label_map, device


@st.cache_resource(show_spinner="Training baseline model…")
def load_baseline():
    # trains on the test csv since thats what we have preprocessed
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    extract_model()
    df = pd.read_csv(TEST_CSV)
    X = df["cleaned_text"].fillna("").tolist()
    y = df["Sentiment"].tolist()

    vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2),
                                  sublinear_tf=True)
    X_vec = vectorizer.fit_transform(X)
    clf = LogisticRegression(max_iter=500, C=1.0)
    clf.fit(X_vec, y)
    return vectorizer, clf


# prediction

def predict_distilbert(text: str):
    tokenizer, model, label_map, device = load_distilbert()
    cleaned = preprocess_bert(text)
    inputs = tokenizer(
        cleaned, return_tensors="pt",
        truncation=True, max_length=128, padding=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()

    # reorder to match our fixed label order
    prob_dict = {label_map[i]: float(probs[i]) for i in range(len(probs))}
    ordered_probs = [prob_dict[l] for l in LABEL_ORDER]
    pred_label = label_map[int(np.argmax(probs))]
    return pred_label, ordered_probs, cleaned


def predict_baseline(text: str):
    vectorizer, clf = load_baseline()
    cleaned = preprocess_baseline(text)
    X_vec = vectorizer.transform([cleaned])
    pred_label = clf.predict(X_vec)[0]
    probs_raw = clf.predict_proba(X_vec)[0]
    classes = list(clf.classes_)
    prob_dict = {classes[i]: float(probs_raw[i]) for i in range(len(classes))}
    ordered_probs = [prob_dict.get(l, 0.0) for l in LABEL_ORDER]
    return pred_label, ordered_probs


# UI helpers

def render_label_badge(label: str):
    color = LABEL_COLOR[label]
    emoji = LABEL_EMOJI[label]
    st.markdown(
        f"""
        <div style="
            background:{color}22; border:2px solid {color};
            border-radius:12px; padding:14px 20px; text-align:center;
            margin:10px 0;">
            <span style="font-size:2.2rem;">{emoji}</span><br>
            <span style="color:{color}; font-size:1.25rem; font-weight:700;">
                {label}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_bars(probs: list):
    for label, prob in zip(LABEL_ORDER, probs):
        color = LABEL_COLOR[label]
        pct   = prob * 100
        st.markdown(
            f"""
            <div style="margin:4px 0;">
                <span style="font-size:0.8rem; color:#555; width:180px;
                             display:inline-block;">{label}</span>
                <div style="display:inline-block; background:#e0e0e0;
                            border-radius:6px; width:55%; height:14px;
                            vertical-align:middle;">
                    <div style="background:{color}; width:{pct:.1f}%;
                                height:100%; border-radius:6px;"></div>
                </div>
                <span style="font-size:0.8rem; color:#333;
                             margin-left:8px;">{pct:.1f}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# page setup

st.set_page_config(
    page_title="COVID-19 Sentiment Analyzer",
    page_icon="🦠",
    layout="wide",
)

st.markdown(
    """
    <h1 style="text-align:center; margin-bottom:0;">
        🦠 COVID-19 Tweet Sentiment Analyzer
    </h1>
    <p style="text-align:center; color:#666; font-size:1rem; margin-top:4px;">
        NLP Group Project · Baseline (TF-IDF + Logistic Regression) vs
        Advanced (DistilBERT)
    </p>
    <hr style="border:none; border-top:1px solid #ddd; margin:12px 0 20px;">
    """,
    unsafe_allow_html=True,
)

# input section
EXAMPLE_TEXT = (
    "Supermarkets are running out of hand sanitizer and toilet paper "
    "because of coronavirus panic buying. This is absolutely ridiculous."
)

# need to set session state before the widget renders, otherwise streamlit complains
if st.session_state.get("_load_example"):
    st.session_state["input_text"] = EXAMPLE_TEXT
    st.session_state["_load_example"] = False

st.subheader("📝 Enter a Tweet or Text")
user_text = st.text_area(
    label="",
    placeholder=(
        "e.g. 'Supermarkets are running out of essential supplies due to "
        "coronavirus panic buying…'"
    ),
    height=130,
    key="input_text",
)

col_btn, col_example = st.columns([1, 4])
with col_btn:
    run_btn = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
with col_example:
    if st.button("Try an example", use_container_width=True):
        st.session_state["_load_example"] = True
        st.rerun()

# results
if run_btn and user_text.strip():
    with st.spinner("Running models…"):
        db_label, db_probs, db_cleaned = predict_distilbert(user_text)
        bl_label, bl_probs            = predict_baseline(user_text)

    st.markdown("---")
    st.subheader("📊 Results")

    col_adv, col_base = st.columns(2)

    with col_adv:
        st.markdown("#### 🤖 Advanced Model — DistilBERT")
        render_label_badge(db_label)
        st.markdown("**Confidence scores:**")
        render_confidence_bars(db_probs)

    with col_base:
        st.markdown("#### 📐 Baseline Model — TF-IDF + Logistic Regression")
        render_label_badge(bl_label)
        st.markdown("**Confidence scores:**")
        render_confidence_bars(bl_probs)

    st.markdown("---")
    if db_label == bl_label:
        st.success(f"✅ Both models agree: **{db_label}**")
    else:
        st.warning(
            f"⚠️ Models disagree — DistilBERT: **{db_label}** | "
            f"Baseline: **{bl_label}**"
        )

    with st.expander("🔧 View preprocessed input (DistilBERT)"):
        st.code(db_cleaned, language=None)

elif run_btn and not user_text.strip():
    st.warning("Please enter some text before clicking Analyze.")

# sidebar
with st.sidebar:
    st.markdown("### ℹ️ About")
    st.markdown(
        """
        This app classifies COVID-19 related text into **5 sentiment categories**:

        | Label | Meaning |
        |-------|---------|
        | 😡 Extremely Negative | Very strong negative sentiment |
        | 😞 Negative | Mild negative sentiment |
        | 😐 Neutral | No strong sentiment |
        | 😊 Positive | Mild positive sentiment |
        | 🤩 Extremely Positive | Very strong positive sentiment |

        **Dataset:** Coronavirus tweets NLP dataset (Kaggle)

        **Models:**
        - *Baseline:* TF-IDF vectorizer + Logistic Regression
        - *Advanced:* Fine-tuned DistilBERT (`distilbert-base-uncased`)
        """
    )
    st.markdown("---")
    st.markdown(
        "<small>IIUM NLP Group Project · Semester 2 2025/2026</small>",
        unsafe_allow_html=True,
    )
