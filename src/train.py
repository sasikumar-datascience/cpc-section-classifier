"""Train the CPC section classifier.

Pipeline: text cleaning -> TF-IDF -> Logistic Regression.
Saves the trained model to models/cpc_classifier.pkl and prints
accuracy + a classification report on a held-out test split.
"""
import os
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_cases.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "cpc_classifier.pkl")


def clean_text(text: str) -> str:
    """Lowercase and remove punctuation/extra spaces."""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["clean_description"] = df["description"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_description"], df["section"], test_size=0.25, random_state=42,
        stratify=df["section"],
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.2f}")
    print(classification_report(y_test, predictions, zero_division=0))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
