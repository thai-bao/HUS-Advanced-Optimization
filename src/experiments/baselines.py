"""Sklearn baseline models for comparison."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge


def run_sklearn_regression_baselines(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    l2_reg: float,
) -> dict[str, np.ndarray]:
    """Train LinearRegression and Ridge and return test predictions."""
    linear = LinearRegression()
    linear.fit(X_train, y_train)

    ridge = Ridge(alpha=l2_reg, random_state=42)
    ridge.fit(X_train, y_train)

    return {
        "LinearRegression": linear.predict(X_test),
        "Ridge": ridge.predict(X_test),
    }


def run_sklearn_softmax_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    l2_reg: float,
) -> np.ndarray:
    """Train multinomial logistic regression baseline."""
    # In sklearn, C = 1 / lambda.
    c = 1.0 / max(l2_reg, 1.0e-8)
    model = LogisticRegression(
        penalty="l2",
        C=c,
        multi_class="multinomial",
        solver="lbfgs",
        max_iter=500,
        n_jobs=None,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model.predict(X_test)
