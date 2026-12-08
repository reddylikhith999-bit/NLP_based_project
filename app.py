"""Interactive NLP Sentiment Dashboard for Amazon Reviews (ANN).

Run with: streamlit run app.py
"""

import html
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import HashingVectorizer


MODEL_PATH = Path(__file__).parent / "sentiment_model.joblib"
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MULTISPACE_RE = re.compile(r"\s+")

SAMPLE_REVIEWS = {
    "Select a sample review...": "",
    "Positive — Wireless Headphones": (
        "Battery life easily lasts 30+ hours, noise cancellation blocks out office "
        "chatter completely, and the ear cushions stay comfortable all day."
    ),
    "Negative — Broken Coffee Maker": (
        "Stopped heating water after just four days of light use. Cheap plastic lid "
        "cracked and customer support never replied. Total waste of money."
    ),
    "Mixed / Nuanced — Laptop Stand": (
        "Solid aluminum build and looks great on my desk, though the hinge is a bit "
        "stiff to adjust at first. Still worth the price."
    ),
}


def preprocess_text(text: str) -> str:
    """Match the exact text normalization used during training."""
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def extract_ngrams(cleaned_text: str) -> tuple[list[str], list[str]]:
    """Extract unigrams and bigrams to visualize NLP tokenization."""
    tokens = re.findall(r"\b\w+\b", cleaned_text)
    bigrams = [f"{tokens[i]} {tokens[i + 1]}" for i in range(len(tokens) - 1)]
    return tokens, bigrams


@st.cache_resource
def load_bundle(model_path: str):
    """Load the trained ANN, metadata, and matching NLP vectorizer."""
    saved_data = joblib.load(model_path)
    n_features = saved_data.get("n_features", 2**18)

    vectorizer = HashingVectorizer(
        n_features=n_features,
        alternate_sign=True,
        ngram_range=(1, 2),
        lowercase=False,
        norm="l2",
        dtype="float32",
    )
    return saved_data, vectorizer


st.set_page_config(
    page_title="Amazon Sentiment Studio | ANN Dashboard",
    page_icon="🛍️",
    layout="wide",
)

# Subtle styling for dashboard cards and badges
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    .stMetric {
        background-color: rgba(128, 128, 128, 0.08);
        padding: 14px 18px;
        border-radius: 10px;
        border: 1px solid rgba(128, 128, 128, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error("Trained ANN model not found (`sentiment_model.joblib`). Run `train.py` first.")
    st.stop()

try:
    bundle, vectorizer = load_bundle(str(MODEL_PATH))
    model = bundle["model"]
except Exception as error:
    st.error(f"Could not load the trained ANN model: {error}")
    st.stop()

# Sidebar: Model Architecture & Controls
with st.sidebar:
    st.header("🧠 Model Telemetry")
    layers = bundle.get("hidden_layer_sizes", (128, 64))
    st.write(f"**Architecture:** Input ({bundle.get('n_features', 2**18):,}) → {' → '.join(map(str, layers))} → Output (2)")
    st.write(f"**Epochs:** {bundle.get('epochs', 1)}")
    st.write(f"**Training Updates:** {bundle.get('training_examples', 0):,}")
    if "training_duration_sec" in bundle:
        st.write(f"**Train Time:** {bundle['training_duration_sec']}s")

    st.divider()
    confidence_threshold = st.slider(
        "Positive Sentiment Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Minimum positive probability required to classify a review as Positive.",
    )
    st.caption("NLP Pipeline: HTML/URL Strip → Lowercase → HashingVectorizer (1–2 n-grams, L2) → MLP ANN")

# Header & Top KPI Row
st.title("🛍️ Amazon Review Sentiment Studio")
st.caption("Real-time NLP inference, token inspection, and neural network diagnostics")

eval_metrics = bundle.get("eval_metrics")
kpi1, kpi2, kpi3, kpi4 = st.columns(4)

with kpi1:
    st.metric(
        "Training Samples",
        f"{bundle.get('training_examples', 0):,}",
    )
with kpi2:
    st.metric(
        "Test Accuracy",
        f"{eval_metrics['accuracy']:.1%}" if eval_metrics else "N/A",
    )
with kpi3:
    st.metric(
        "Macro F1 Score",
        f"{eval_metrics['macro_f1']:.3f}" if eval_metrics else "N/A",
    )
with kpi4:
    st.metric(
        "Hashed N-Gram Space",
        f"{bundle.get('n_features', 2**18):,}",
    )

st.divider()

# Dashboard Tabs
tab_live, tab_batch, tab_perf = st.tabs(
    ["🔍 Live Review Analyzer", "📂 Batch Review Scanner", "📊 Model & Training Analytics"]
)

# --- TAB 1: LIVE REVIEW ANALYZER ---
with tab_live:
    col_input, col_result = st.columns([1.25, 1], gap="large")

    with col_input:
        st.subheader("Input Review")
        preset = st.selectbox("Quick test presets", list(SAMPLE_REVIEWS.keys()))
        review_text = st.text_area(
            "Enter or edit product review",
            value=SAMPLE_REVIEWS[preset],
            placeholder="Paste an Amazon product review here...",
            height=180,
        )
        analyze_clicked = st.button("Analyze Sentiment", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Prediction Breakdown")
        if analyze_clicked or review_text.strip():
            cleaned = preprocess_text(review_text)
            if not cleaned:
                st.warning("Please enter readable review text.")
            else:
                features = vectorizer.transform([cleaned])
                probs = model.predict_proba(features)[0]
                neg_prob, pos_prob = float(probs[0]), float(probs[1])
                is_positive = pos_prob >= confidence_threshold

                if is_positive:
                    st.success(f"### ✅ Positive Sentiment ({pos_prob:.1%})")
                else:
                    st.error(f"### ❌ Negative Sentiment ({neg_prob:.1%})")

                m1, m2 = st.columns(2)
                m1.metric("Positive Confidence", f"{pos_prob:.1%}")
                m2.metric("Negative Confidence", f"{neg_prob:.1%}")

                prob_df = pd.DataFrame(
                    {"Probability": [neg_prob * 100, pos_prob * 100]},
                    index=["Negative", "Positive"],
                )
                st.bar_chart(prob_df, height=180)

                tokens, bigrams = extract_ngrams(cleaned)
                with st.expander("🔎 Inspect NLP Preprocessing & N-Grams"):
                    st.write("**Normalized Text:**")
                    st.code(cleaned, language="text")
                    st.write(f"**Unigrams ({len(tokens)}):** {', '.join(tokens[:25])}")
                    st.write(f"**Bigrams ({len(bigrams)}):** {', '.join(bigrams[:20])}")
        else:
            st.info("Type a review or choose a preset on the left to inspect sentiment probabilities.")

# --- TAB 2: BATCH REVIEW SCANNER ---
with tab_batch:
    st.subheader("Analyze Multiple Reviews at Once")
    st.write("Paste multiple reviews (one per line) or upload a `.txt` / `.csv` file.")

    uploaded_file = st.file_uploader("Upload TXT (one review per line) or CSV (with a 'review' column)", type=["txt", "csv"])
    batch_lines = st.text_area(
        "Or paste multiple reviews (one per line)",
        height=140,
        placeholder="Great quality and fast shipping!\nBroke on the first day, very disappointed.\nWorks okay for the price.",
    )

    if st.button("Run Batch Prediction", type="primary"):
        raw_reviews = []
        if uploaded_file is not None:
            if uploaded_file.name.endswith(".csv"):
                df_in = pd.read_csv(uploaded_file)
                text_col = "review" if "review" in df_in.columns else df_in.columns[0]
                raw_reviews.extend(df_in[text_col].dropna().astype(str).tolist())
            else:
                content = uploaded_file.read().decode("utf-8", errors="replace")
                raw_reviews.extend([line for line in content.splitlines() if line.strip()])

        if batch_lines.strip():
            raw_reviews.extend([line for line in batch_lines.splitlines() if line.strip()])

        if not raw_reviews:
            st.warning("Provide at least one review via text box or file upload.")
        else:
            cleaned_list = [preprocess_text(r) for r in raw_reviews]
            valid_pairs = [(r, c) for r, c in zip(raw_reviews, cleaned_list) if c]

            X_batch = vectorizer.transform([c for _, c in valid_pairs])
            probs_batch = model.predict_proba(X_batch)

            results_df = pd.DataFrame(
                {
                    "Review": [r for r, _ in valid_pairs],
                    "Sentiment": [
                        "Positive" if p[1] >= confidence_threshold else "Negative"
                        for p in probs_batch
                    ],
                    "Positive_Prob": np.round(probs_batch[:, 1] * 100, 1),
                    "Negative_Prob": np.round(probs_batch[:, 0] * 100, 1),
                }
            )

            pos_count = int((results_df["Sentiment"] == "Positive").sum())
            neg_count = int((results_df["Sentiment"] == "Negative").sum())

            b1, b2, b3 = st.columns(3)
            b1.metric("Total Analyzed", len(results_df))
            b2.metric("Positive Reviews", f"{pos_count} ({pos_count / len(results_df):.0%})")
            b3.metric("Negative Reviews", f"{neg_count} ({neg_count / len(results_df):.0%})")

            st.dataframe(results_df, use_container_width=True)
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=results_df.to_csv(index=False).encode("utf-8"),
                file_name="amazon_sentiment_predictions.csv",
                mime="text/csv",
            )

# --- TAB 3: MODEL & TRAINING ANALYTICS ---
with tab_perf:
    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.subheader("Training Loss Curve")
        history = bundle.get("training_history", [])
        if history:
            hist_df = pd.DataFrame(history).set_index("step")[["loss"]]
            st.line_chart(hist_df, height=260)
        else:
            st.info("Re-run updated `train.py` to populate the training loss curve.")

    with c2:
        st.subheader("Confusion Matrix (Test Set)")
        if eval_metrics and "confusion_matrix" in eval_metrics:
            cm_df = pd.DataFrame(
                eval_metrics["confusion_matrix"],
                index=["Actual Negative", "Actual Positive"],
                columns=["Predicted Negative", "Predicted Positive"],
            )
            st.dataframe(cm_df, use_container_width=True)

            p1, p2 = st.columns(2)
            p1.metric("Macro Precision", f"{eval_metrics['precision']:.3f}")
            p2.metric("Macro Recall", f"{eval_metrics['recall']:.3f}")
        else:
            st.info("Run `train.py` with `--test-file` to populate test metrics and the confusion matrix.")