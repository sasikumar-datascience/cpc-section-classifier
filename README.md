# BERT-Based CPC Section Analyzer

AI-powered legal information retrieval system that maps natural-language legal queries / case descriptions to relevant **Civil Procedure Code (CPC)** sections using a fine-tuned **Legal-BERT** transformer model, served through a FastAPI backend with a web interface.

## Tech Stack
Python · PyTorch · Hugging Face Transformers · Legal-BERT (`nlpaueb/legal-bert-base-uncased`) · FastAPI · Pandas · Scikit-learn · HTML/CSS/JavaScript

## How It Works
1. User enters a legal query or case description in natural language
2. Text is cleaned and tokenized with the Legal-BERT tokenizer (max length 256)
3. Fine-tuned Legal-BERT predicts applicable CPC sections (multi-label classification — one case can map to multiple sections)
4. Sections are ranked by confidence score and displayed with titles/descriptions

## Training Details
- Dataset: case descriptions paired with applicable CPC section labels (`cpc_dataset1.csv`, converted from Excel)
- Labels parsed and multi-hot encoded; 80/20 train/validation split
- Model: `AutoModelForSequenceClassification` from `nlpaueb/legal-bert-base-uncased`, `problem_type="multi_label_classification"`
- Hyperparameters: learning rate 2e-5, 2 epochs, train batch 4, eval batch 8, weight decay 0.01
- Metrics: micro/macro precision, recall and F1-score (sigmoid threshold 0.5)

## Project Structure
```
src/train.py     # Legal-BERT fine-tuning pipeline
src/predict.py   # Predict CPC sections for a new query
requirements.txt
data/            # cpc_dataset1.csv (case descriptions + section labels)
```

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py "The defendant did not appear after summons was served"
```

## Future Work
Extend to IPC/CrPC, handle legislative amendments, improve ambiguous-query handling and cross-section referencing.
