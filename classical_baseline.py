"""
Classical baseline: train ordinary ML classifiers on a small 2-D dataset.

Dataset: two interleaving half-moons (sklearn's make_moons) — a classic
binary-classification toy problem. Two features (x, y), label 0 or 1.

Run:
    python classical_baseline.py
"""

import numpy as np
from sklearn.datasets import make_moons
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def load_data(n_samples: int = 60, noise: float = 0.15, random_state: int = 42):
    """Return (X_train, X_test, y_train, y_test) — same split as quantum_demo.py."""
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    return train_test_split(X, y, test_size=20, random_state=42)


def run() -> dict:
    X_train, X_test, y_train, y_test = load_data()

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        results[name] = round(float(acc), 4)
        print(f"{name:22s} test accuracy: {acc:.4f}")
    print(f"Train size: {len(X_train)}, test size: {len(X_test)}")
    return results


if __name__ == "__main__":
    print("== Classical ML baseline (make_moons, 2 features) ==")
    run()
