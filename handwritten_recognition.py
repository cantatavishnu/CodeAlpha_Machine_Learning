"""
CodeAlpha Task 3: Handwritten Character Recognition
Recognizes handwritten digits (0–9) using scikit-learn's built-in digits dataset.
The dataset contains small 8x8 grayscale digit images.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay
)

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

def main():
    digits = load_digits()
    X, y = digits.data, digits.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=5, gamma="scale")
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print("HANDWRITTEN DIGIT RECOGNITION")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    pd.DataFrame({
        "actual_digit": y_test,
        "predicted_digit": predictions
    }).to_csv(OUTPUT / "predictions.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, cmap="Blues")
    ax.set_title("Confusion Matrix — Handwritten Digit Recognition")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Save a grid of sample predictions for easy project demonstration.
    fig, axes = plt.subplots(2, 5, figsize=(9, 4))
    for i, ax in enumerate(axes.flat):
        ax.imshow(X_test[i].reshape(8, 8), cmap="gray_r")
        ax.set_title(f"Actual: {y_test[i]} | Pred: {predictions[i]}")
        ax.axis("off")
    fig.suptitle("Sample Handwritten Digit Predictions")
    fig.tight_layout()
    fig.savefig(OUTPUT / "sample_predictions.png", dpi=150)
    plt.close(fig)
    print(f"\nFiles saved in: {OUTPUT.resolve()}")

if __name__ == "__main__":
    main()
