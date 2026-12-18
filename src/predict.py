"""Predict the CPC section for a legal case description.

Usage:
    python src/predict.py "The accused stole a phone from a shop"
"""
import os
import sys

import joblib

from train import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "cpc_classifier.pkl")


def predict_section(description: str) -> str:
    model = joblib.load(MODEL_PATH)
    return model.predict([clean_text(description)])[0]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "<case description>"')
        sys.exit(1)
    text = " ".join(sys.argv[1:])
    print(f"Predicted section: {predict_section(text)}")
