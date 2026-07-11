#!/usr/bin/env python
"""Benchmark a set of scikit-learn classifiers on a real dataset and report
accuracy/time/memory/energy trade-offs.

Usage:
    python scripts/run_benchmark.py --dataset credit-g
    python scripts/run_benchmark.py --dataset adult --no-energy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmark.core import run_benchmark
from benchmark.datasets import DATASETS, load_dataset, make_pipeline_estimators
from benchmark.estimators import DEFAULT_ESTIMATORS
from benchmark.plotting import plot_tradeoffs

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), default="credit-g")
    parser.add_argument(
        "--no-energy",
        action="store_true",
        help="Skip energy/CO2 tracking (codecarbon), e.g. if it isn't installed or fails on this machine.",
    )
    args = parser.parse_args()

    print(f"Loading dataset '{args.dataset}' from OpenML...")
    X_train, X_test, y_train, y_test, preprocessor = load_dataset(args.dataset)
    estimators = make_pipeline_estimators(DEFAULT_ESTIMATORS, preprocessor)

    print(f"Benchmarking {len(estimators)} estimators...")
    df = run_benchmark(
        estimators,
        X_train,
        y_train,
        X_test,
        y_test,
        track_energy=not args.no_energy,
    )
    df = df.sort_values("accuracy", ascending=False).reset_index(drop=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    csv_path = RESULTS_DIR / f"{args.dataset}_results.csv"
    df.to_csv(csv_path, index=False)
    plot_paths = plot_tradeoffs(df, RESULTS_DIR, prefix=args.dataset)

    print()
    print(df.to_string(index=False))
    print(f"\nSaved results to {csv_path}")
    for path in plot_paths:
        print(f"Saved plot to {path}")


if __name__ == "__main__":
    main()
