"""Fast unit tests using synthetic data -- no network access required, so
these run in CI without touching OpenML."""

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from benchmark.core import run_benchmark

EXPECTED_COLUMNS = {
    "name",
    "accuracy",
    "f1_macro",
    "train_time_s",
    "inference_time_s",
    "peak_memory_mb",
    "energy_kwh",
    "co2_kg",
}


def test_run_benchmark_returns_one_row_per_estimator():
    X, y = make_classification(n_samples=200, n_features=8, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    estimators = {
        "logistic_regression": LogisticRegression(max_iter=200),
        "decision_tree": DecisionTreeClassifier(random_state=0),
    }
    df = run_benchmark(estimators, X_train, y_train, X_test, y_test, track_energy=False)

    assert set(df["name"]) == set(estimators)
    assert EXPECTED_COLUMNS.issubset(df.columns)
    assert (df["accuracy"] >= 0).all() and (df["accuracy"] <= 1).all()
    assert (df["train_time_s"] >= 0).all()
    assert (df["peak_memory_mb"] >= 0).all()


def test_run_benchmark_without_energy_tracking_leaves_energy_columns_none():
    X, y = make_classification(n_samples=100, n_features=5, random_state=1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)

    estimators = {"logistic_regression": LogisticRegression(max_iter=200)}
    df = run_benchmark(estimators, X_train, y_train, X_test, y_test, track_energy=False)

    assert df.loc[0, "energy_kwh"] is None
    assert df.loc[0, "co2_kg"] is None
