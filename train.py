"""Train an ANN sentiment classifier for Amazon reviews using NLP preprocessing.

Dataset labels:
    __label__1 = negative
    __label__2 = positive

Example:
    python train.py --train-file archive/train.ft.txt --test-file archive/test.ft.txt --epochs 2
"""

import argparse
import html
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.neural_network import MLPClassifier


N_FEATURES = 2**18
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MULTISPACE_RE = re.compile(r"\s+")
LABEL_RE = re.compile(r"^(__label__[12])\s+(.*)$")


def preprocess_text(text: str) -> str:
    """Normalize raw review text for NLP feature extraction."""
    text = html.unescape(text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = text.lower()
    text = MULTISPACE_RE.sub(" ", text).strip()
    return text


def build_vectorizer(n_features: int) -> HashingVectorizer:
    """Create the NLP feature extractor shared across training and inference."""
    return HashingVectorizer(
        n_features=n_features,
        alternate_sign=True,
        ngram_range=(1, 2),
        lowercase=False,  # Already lowercased in preprocess_text
        norm="l2",
        dtype=np.float32,
    )


def read_reviews(file_path: Path, batch_size: int, max_samples: int | None = None):
    """Yield cleaned review batches without loading the full dataset into memory."""
    texts, labels = [], []
    total_read = 0

    with open(file_path, "r", encoding="utf-8", errors="replace") as file:
        for line in file:
            match = LABEL_RE.match(line.rstrip("\r\n"))
            if not match:
                continue

            label, raw_review = match.groups()
            cleaned = preprocess_text(raw_review)
            if not cleaned:
                continue

            texts.append(cleaned)
            labels.append(0 if label == "__label__1" else 1)
            total_read += 1

            if len(texts) >= batch_size:
                yield texts, np.asarray(labels, dtype=np.int64)
                texts, labels = [], []

            if max_samples is not None and total_read >= max_samples:
                break

    if texts:
        yield texts, np.asarray(labels, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(
        description="Train an ANN for Amazon review sentiment."
    )
    parser.add_argument("--train-file", required=True, help="Path to training data")
    parser.add_argument("--test-file", help="Optional path to test data")
    parser.add_argument(
        "--model-out",
        default="sentiment_model.joblib",
        help="Saved model path",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Reviews per training batch",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of passes over the training set",
    )
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument(
        "--hidden-layers",
        type=int,
        nargs="+",
        default=[128, 64],
        help="ANN hidden layer sizes, e.g. --hidden-layers 128 64",
    )
    args = parser.parse_args()

    train_path = Path(args.train_file)
    if not train_path.is_file():
        raise FileNotFoundError(f"Training file not found: {train_path}")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    rng = np.random.default_rng(42)
    vectorizer = build_vectorizer(N_FEATURES)

    model = MLPClassifier(
        hidden_layer_sizes=tuple(args.hidden_layers),
        activation="relu",
        solver="adam",
        alpha=1e-4,  # L2 regularization helps prevent overfitting on text features
        batch_size="auto",
        learning_rate_init=0.001,
        max_iter=1,
        random_state=42,
    )

    total_steps = 0
    for epoch in range(1, args.epochs + 1):
        epoch_samples = 0
        for texts, labels in read_reviews(
            train_path,
            args.batch_size,
            args.max_train_samples,
        ):
            indices = rng.permutation(len(labels))
            shuffled_texts = [texts[i] for i in indices]
            shuffled_labels = labels[indices]

            features = vectorizer.transform(shuffled_texts)
            model.partial_fit(features, shuffled_labels, classes=np.array([0, 1]))
            epoch_samples += len(shuffled_labels)
            total_steps += len(shuffled_labels)
            print(
                f"Epoch {epoch}/{args.epochs} | Trained on {epoch_samples:,} reviews "
                f"(total updates: {total_steps:,})"
            )

        if epoch_samples == 0:
            raise ValueError("No valid reviews found in the training file.")

    output_path = Path(args.model_out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "n_features": N_FEATURES,
            "hidden_layer_sizes": tuple(args.hidden_layers),
            "training_examples": total_steps,
        },
        output_path,
    )
    print(f"Saved ANN model to: {output_path.resolve()}")

    if args.test_file:
        test_path = Path(args.test_file)
        if not test_path.is_file():
            raise FileNotFoundError(f"Test file not found: {test_path}")

        true_labels, predicted_labels = [], []
        for texts, labels in read_reviews(
            test_path,
            args.batch_size,
            args.max_test_samples,
        ):
            predictions = model.predict(vectorizer.transform(texts))
            true_labels.extend(labels)
            predicted_labels.extend(predictions)

        if true_labels:
            acc = accuracy_score(true_labels, predicted_labels)
            macro_f1 = f1_score(true_labels, predicted_labels, average="macro")
            print(f"Test accuracy: {acc:.4f} | Macro F1: {macro_f1:.4f}")
            print(
                classification_report(
                    true_labels,
                    predicted_labels,
                    target_names=["Negative", "Positive"],
                )
            )


if __name__ == "__main__":
    main()