"""
CodeAlpha Task 1: Credit Scoring Model
Educational demonstration using a reproducible synthetic dataset.
Do not use this demo for real lending or credit decisions.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, ConfusionMatrixDisplay,
    RocCurveDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

RANDOM_STATE = 42
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

def make_demo_data(n=2500, random_state=RANDOM_STATE):
    """Create clearly labelled synthetic credit-like data for practice."""
    rng = np.random.default_rng(random_state)
    age = rng.integers(21, 70, n)
    income = np.clip(rng.normal(52000, 19000, n), 12000, 160000)
    debt = np.clip(rng.normal(14000, 9000, n), 0, 70000)
    payment_history = rng.integers(0, 13, n)  # on-time payments in last 12 months
    employment_years = np.clip(rng.normal(5, 3, n), 0, 35)
    employment_type = rng.choice(["Salaried", "Self-employed", "Other"], n,
                                 p=[0.62, 0.25, 0.13])
    debt_to_income = debt / income
    # Synthetic rule with noise: 1 = lower-risk example, 0 = higher-risk example.
    score = (0.10 * (age - 35) / 10
             + 0.55 * (payment_history / 12)
             + 0.20 * (employment_years / 10)
             + 0.35 * (income / 60000)
             - 0.85 * debt_to_income
             + rng.normal(0, 0.35, n))
    probability = 1 / (1 + np.exp(-score))
    approved = (rng.random(n) < probability).astype(int)
    return pd.DataFrame({
        "age": age, "annual_income": income.round(2),
        "total_debt": debt.round(2), "on_time_payments": payment_history,
        "employment_years": employment_years.round(1),
        "employment_type": employment_type,
        "debt_to_income": debt_to_income.round(3),
        "creditworthy_demo_label": approved
    })

def main():
    df = make_demo_data()
    df.to_csv(OUTPUT / "synthetic_credit_data.csv", index=False)
    target = "creditworthy_demo_label"
    X, y = df.drop(columns=target), df[target]
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    preprocess = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=8, random_state=RANDOM_STATE,
            class_weight="balanced"
        )
    }
    rows = []
    best_name, best_model, best_auc = None, None, -1
    for name, estimator in models.items():
        model = Pipeline([("preprocess", preprocess), ("model", estimator)])
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1_score": f1_score(y_test, pred, zero_division=0),
            "roc_auc": auc
        })
        if auc > best_auc:
            best_name, best_model, best_auc = name, model, auc

    results = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    results.to_csv(OUTPUT / "model_metrics.csv", index=False)
    print("\nCREDIT SCORING MODEL — TEST RESULTS")
    print(results.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSelected model by ROC-AUC: {best_name}")
    best_pred = best_model.predict(X_test)
    print("\nClassification report:")
    print(classification_report(y_test, best_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, best_pred, ax=ax, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {best_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, estimator in models.items():
        model = Pipeline([("preprocess", preprocess), ("model", estimator)])
        model.fit(X_train, y_train)
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.set_title("ROC Curves — Credit Scoring Demo")
    fig.tight_layout()
    fig.savefig(OUTPUT / "roc_curves.png", dpi=150)
    plt.close(fig)
    print(f"\nFiles saved in: {OUTPUT.resolve()}")

if __name__ == "__main__":
    main()
