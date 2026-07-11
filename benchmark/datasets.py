"""Loaders for real, non-toy benchmark datasets.

Deliberately avoids sklearn's built-in toy sets (iris, digits) -- they're
tiny and clean enough that every model trains in milliseconds, which hides
the accuracy/cost trade-offs this project exists to measure. Both datasets
below come from OpenML and have a realistic mix of numeric/categorical
features and a few thousand rows.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASETS = {
    # 1,000 rows, 20 features, binary target (good/bad credit risk).
    "credit-g": dict(name="credit-g", version=1),
    # ~48,000 rows, 14 features, binary target (income <=50K / >50K).
    "adult": dict(name="adult", version=2),
}


def _build_preprocessor(X) -> ColumnTransformer:
    categorical = X.select_dtypes(include=["category", "object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["category", "object"]).columns.tolist()
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def load_dataset(dataset: str, test_size: float = 0.25, random_state: int = 42):
    """Fetch an OpenML dataset and return (X_train, X_test, y_train, y_test,
    preprocessor). `preprocessor` is an unfitted ColumnTransformer handling
    the numeric/categorical split -- combine it with an estimator via
    `make_pipeline_estimators` before fitting.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {list(DATASETS)}")

    data = fetch_openml(as_frame=True, **DATASETS[dataset])
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    preprocessor = _build_preprocessor(X)
    return X_train, X_test, y_train, y_test, preprocessor


def make_pipeline_estimators(estimators: dict, preprocessor: ColumnTransformer) -> dict:
    """Wrap each estimator in a Pipeline with the shared preprocessor, so
    benchmarking measures the cost of the full real-world pipeline
    (encoding + scaling + fit), not just the bare model call.
    """
    return {
        name: Pipeline([("preprocess", preprocessor), ("model", estimator)])
        for name, estimator in estimators.items()
    }
