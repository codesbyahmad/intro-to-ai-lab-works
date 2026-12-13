"""Train a tumour classifier and save model.pkl + metadata.json.

Run once: python train.py
Uses scikit-learn's built-in Breast Cancer Wisconsin dataset.
"""

import json
import pickle
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
SEED = 42

FEATURES = [
    "mean radius",
    "mean texture",
    "mean area",
    "mean smoothness",
    "mean concavity",
    "mean symmetry",
]


def main() -> None:
    data = load_breast_cancer(as_frame=True)
    X = data.frame[FEATURES]
    y = data.target  # 0 = malignant, 1 = benign

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    cm = confusion_matrix(y_test, pred).tolist()
    print(f"Test accuracy: {acc:.3f}")
    print("Confusion matrix [[TN, FP], [FN, TP]] (0=malignant):", cm)

    with open(BASE / "model.pkl", "wb") as f:
        pickle.dump(model, f)

    meta = {
        "accuracy": round(acc, 3),
        "confusion_matrix": cm,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "features": [
            {
                "name": col,
                "min": round(float(X[col].min()), 4),
                "max": round(float(X[col].max()), 4),
                "mean": round(float(X[col].mean()), 4),
            }
            for col in FEATURES
        ],
    }
    (BASE / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Saved model.pkl and metadata.json")


if __name__ == "__main__":
    main()
