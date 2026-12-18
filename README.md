# Smart CPC Section Classifier & Legal Offence Analyzer

NLP text classification system that maps legal case descriptions to relevant CPC sections.

## Tech Stack
Python · NLP · Text Classification · Scikit-learn · TF-IDF · Logistic Regression · Pandas

## What it does
- Cleans legal text descriptions (lowercasing, punctuation removal)
- Converts text to TF-IDF features (unigrams + bigrams)
- Trains a Logistic Regression classifier to predict the CPC section
- Predicts the section for a new case description from the command line

## Project Structure
```
data/sample_cases.csv   # Sample dataset of case descriptions and sections
src/train.py            # Training pipeline + evaluation
src/predict.py          # Predict section for a new description
requirements.txt
```

## Results
- Sample dataset: 50 case descriptions across 5 sections (Theft, Extortion, Grievous Hurt, Causing Death by Negligence, Cheating)
- Test accuracy: 85% on a held-out 25% test split

## How to Run
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py "The accused stole a phone from a shop"
```

## My Contribution
Text preprocessing, TF-IDF feature engineering, model training/evaluation and the prediction workflow.
