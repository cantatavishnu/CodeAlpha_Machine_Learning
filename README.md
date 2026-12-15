# CodeAlpha Task 1 — Credit Scoring Model

## Objective
Build a supervised classification model that estimates a demonstration creditworthiness label from financial and employment-style features.

## Dataset
The script creates a **synthetic dataset** for learning and reproducibility. It is not real customer or bank data and must not be used for real credit decisions.

## Algorithms
- Logistic Regression
- Random Forest

## Features
Age, annual income, total debt, on-time payment count, employment years, employment type, and debt-to-income ratio.

## Evaluation
Accuracy, precision, recall, F1-score, ROC-AUC, classification report, confusion matrix, and ROC curve.

## Run
```bash
python -m pip install -r requirements.txt
python credit_scoring.py
```

Generated CSV files and charts are saved in `outputs/`.

## Limitations
The labels are generated from an illustrative formula, so the scores only measure how well models learn this synthetic pattern. This project is for education, not lending, eligibility, or financial advice.
