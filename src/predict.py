"""Predict applicable CPC sections for a legal query with fine-tuned Legal-BERT.

Usage:
    python src/predict.py "The defendant did not appear after summons was served"
"""
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = "legalbert_cpc_saved"
THRESHOLD = 0.5


def predict_sections(query: str, top_k: int = 5):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()

    encoding = tokenizer(query, truncation=True, padding="max_length",
                         max_length=256, return_tensors="pt")
    with torch.no_grad():
        logits = model(**encoding).logits
    probs = torch.sigmoid(logits).squeeze().numpy()

    ranked = np.argsort(probs)[::-1][:top_k]
    return [
        (model.config.id2label[int(i)], round(float(probs[i]), 4))
        for i in ranked if probs[i] >= THRESHOLD
    ] or [(model.config.id2label[int(ranked[0])], round(float(probs[ranked[0]]), 4))]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python src/predict.py "<legal query>"')
        sys.exit(1)
    for section, score in predict_sections(" ".join(sys.argv[1:])):
        print(f"{section}: {score}")
