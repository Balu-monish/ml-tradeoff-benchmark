"""Core benchmarking logic.

Fits and evaluates one estimator at a time, measuring both quality
(accuracy, F1) and cost (training time, inference time, peak memory,
and optionally energy/CO2 via codecarbon). This is the numeric
alternative to hand-waved "Low/Moderate/High" resource labels.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

try:
    from codecarbon import EmissionsTracker

    _HAS_CODECARBON = True
except ImportError:
    _HAS_CODECARBON = False


@dataclass
class BenchmarkResult:
    name: str
    accuracy: float
    f1_macro: float
    train_time_s: float
    inference_time_s: float
    peak_memory_mb: float
    energy_kwh: Optional[float] = None
    co2_kg: Optional[float] = None


def _fit_with_energy_tracking(model: Any, X_train, y_train, track_energy: bool):
    """Fit `model`, returning (energy_kwh, co2_kg). Both are None if energy
    tracking was disabled, codecarbon isn't installed, or the underlying
    hardware sensors codecarbon needs aren't available on this machine
    (common on VMs/CI) -- in that case we still fit the model, just without
    energy numbers, rather than failing the whole benchmark run.
    """
    if not track_energy or not _HAS_CODECARBON:
        model.fit(X_train, y_train)
        return None, None

    tracker = EmissionsTracker(log_level="error", save_to_file=False)
    try:
        tracker.start()
        model.fit(X_train, y_train)
        co2_kg = tracker.stop()
        energy_kwh = tracker.final_emissions_data.energy_consumed
        return energy_kwh, co2_kg
    except Exception:
        return None, None


def benchmark_estimator(
    name: str,
    estimator: Any,
    X_train,
    y_train,
    X_test,
    y_test,
    track_energy: bool = True,
) -> BenchmarkResult:
    """Fit and evaluate a single estimator (or Pipeline), returning a
    BenchmarkResult with quality and cost metrics."""
    model = clone(estimator)

    tracemalloc.start()
    start = time.perf_counter()
    energy_kwh, co2_kg = _fit_with_energy_tracking(model, X_train, y_train, track_energy)
    train_time_s = time.perf_counter() - start
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    start = time.perf_counter()
    predictions = model.predict(X_test)
    inference_time_s = time.perf_counter() - start

    return BenchmarkResult(
        name=name,
        accuracy=accuracy_score(y_test, predictions),
        f1_macro=f1_score(y_test, predictions, average="macro"),
        train_time_s=train_time_s,
        inference_time_s=inference_time_s,
        peak_memory_mb=peak_bytes / (1024**2),
        energy_kwh=energy_kwh,
        co2_kg=co2_kg,
    )


def run_benchmark(
    estimators: dict[str, Any],
    X_train,
    y_train,
    X_test,
    y_test,
    track_energy: bool = True,
) -> pd.DataFrame:
    """Benchmark every estimator in `estimators` on the same train/test split
    and return one row of metrics per estimator."""
    results = [
        benchmark_estimator(name, estimator, X_train, y_train, X_test, y_test, track_energy)
        for name, estimator in estimators.items()
    ]
    return pd.DataFrame(result.__dict__ for result in results)
