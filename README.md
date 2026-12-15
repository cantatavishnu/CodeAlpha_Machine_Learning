# CodeAlpha Task 3 — Handwritten Character Recognition

## Objective
Recognize handwritten digits from images and classify them from 0 to 9.

## Dataset
Uses scikit-learn's built-in Digits dataset: 1,797 labelled grayscale images, each represented as an 8×8 pixel image. No separate download is required.

## Approach
- Image pixel values are used as numeric features.
- StandardScaler standardizes the feature values.
- Support Vector Machine (SVM) with an RBF kernel learns to classify the digits.

## Evaluation
Accuracy, precision, recall, F1-score, classification report, and confusion matrix. A sample prediction image is also saved.

## Run
```bash
python -m pip install -r requirements.txt
python handwritten_recognition.py
```

Generated results are saved in `outputs/`.

## Note
This is a lightweight, reproducible classical machine-learning implementation. The task sheet mentions CNN as an example; this version uses SVM rather than a CNN, making it easier to run on a normal laptop without a deep-learning framework.

## Task 3: Handwritten Character Recognition

### Description
This project recognizes handwritten digits (0-9)
using Machine Learning and Python.

### Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

### Algorithm
Support Vector Classifier (SVC)

### Dataset
Scikit-learn Digits Dataset

### Features
- Data preprocessing
- Model training
- Digit prediction
- Accuracy evaluation
- Classification report
- Confusion matrix
- CSV prediction export

### Output
Predictions are saved in digit_predictions.csv.

### How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Run the Python file:
   python handwritten_recognition.py
