"""Fine-tune Legal-BERT for multi-label CPC section classification.

Dataset: data/cpc_dataset1.csv with columns
    "Statement (Complaint / Case Description)" and "Section No."
One case can map to multiple CPC sections, so labels are multi-hot encoded
and the model is trained as multi_label_classification.
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cpc_dataset1.csv")
MODEL_NAME = "nlpaueb/legal-bert-base-uncased"
TEXT_COL = "Statement (Complaint / Case Description)"
LABEL_COL = "Section No."
MAX_LEN = 256


def parse_sections(value):
    if pd.isna(value):
        return []
    return [p.strip() for p in str(value).replace(",", ";").split(";") if p.strip()]


class CPCDataset(Dataset):
    def __init__(self, df, tokenizer):
        self.texts = df[TEXT_COL].tolist()
        self.labels = df["multilabel"].tolist()
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]), truncation=True, padding="max_length",
            max_length=MAX_LEN, return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "labels": torch.tensor(self.labels[idx], dtype=torch.float),
        }


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = (sigmoid(logits) >= 0.5).astype(int)
    labels = labels.astype(int)
    return {
        "micro_f1": f1_score(labels, preds, average="micro", zero_division=0),
        "micro_precision": precision_score(labels, preds, average="micro", zero_division=0),
        "micro_recall": recall_score(labels, preds, average="micro", zero_division=0),
        "macro_f1": f1_score(labels, preds, average="macro", zero_division=0),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    df["labels_list"] = df[LABEL_COL].apply(parse_sections)

    all_labels = sorted({lab for row in df["labels_list"] for lab in row})
    label2id = {lab: i for i, lab in enumerate(all_labels)}
    id2label = {i: lab for lab, i in label2id.items()}
    num_labels = len(all_labels)

    def labels_to_multihot(labels):
        vec = np.zeros(num_labels, dtype=int)
        for lab in labels:
            if lab in label2id:
                vec[label2id[lab]] = 1
        return vec

    df["multilabel"] = df["labels_list"].apply(labels_to_multihot)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels,
        problem_type="multi_label_classification",
        id2label=id2label, label2id=label2id,
    )

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)
    train_dataset = CPCDataset(train_df, tokenizer)
    val_dataset = CPCDataset(val_df, tokenizer)

    training_args = TrainingArguments(
        output_dir="legalbert-cpc-finetuned",
        save_steps=500, logging_steps=50,
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        weight_decay=0.01,
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model, args=training_args,
        train_dataset=train_dataset, eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt"),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model("legalbert_cpc_saved")
    tokenizer.save_pretrained("legalbert_cpc_saved")


if __name__ == "__main__":
    main()
