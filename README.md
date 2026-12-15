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
