# 🛍️ Amazon Review Sentiment Studio (ANN-Based NLP Classifier)

An end-to-end Natural Language Processing (NLP) machine learning project that classifies Amazon product reviews as **Positive** or **Negative** using an Artificial Neural Network (`MLPClassifier`) and serves real-time predictions and diagnostics through an interactive Streamlit dashboard.

---

## ✨ Features

* **NLP Text Preprocessing:** Cleans HTML tags, HTML entities, URLs, and irregular whitespace while normalizing casing consistently across training and inference.
* **Memory-Efficient Feature Extraction:** Converts unigrams and bigrams into L2-normalized sparse vectors using `HashingVectorizer` ($2^{18}$ features), enabling scalable training without building a massive vocabulary in memory.
* **Streaming ANN Training:** Reads FastText-formatted datasets (`__label__1` = Negative, `__label__2` = Positive) in mini-batches via `partial_fit`, tracking batch loss curves and evaluation metrics (Accuracy, Macro F1, Precision, Recall, and Confusion Matrix).
* **Interactive Streamlit Dashboard (`app.py`):**
  * **Live Review Analyzer:** Classify individual reviews with an adjustable confidence threshold, probability bar chart, and n-gram token inspection.
  * **Batch Review Scanner:** Analyze multiple pasted reviews or uploaded `.txt` / `.csv` files and export predictions to CSV.
  * **Model & Training Analytics:** Inspect the training loss curve, test metrics, and confusion matrix.

---

## 📁 Project Structure

```text
NLP_based_project/
├── train.py               # Trains the ANN classifier and saves model + telemetry
├── app.py                 # Interactive Streamlit sentiment dashboard
├── requirements.txt       # Python dependencies
├── README.md              # Project documentation
└── sentiment_model.joblib # Saved ANN model & metrics (generated after training)