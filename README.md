# ml-tradeoff-benchmark

Benchmarks scikit-learn classifiers on **accuracy vs. cost** -- training
time, inference time, peak memory, and (optionally) real energy/CO2 usage
-- instead of just reporting accuracy, which hides the trade-off that
actually matters when picking a model for production.

## Why

Accuracy leaderboards are easy to find. What's harder to find is: *how much
more does that extra 2% accuracy cost you in training time, memory, or
energy?* This tool answers that directly, with numbers you can reproduce,
on real (non-toy) datasets.

## Example output (`adult` dataset, ~48K rows)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/adult_accuracy_vs_time-dark.png">
  <img alt="Accuracy vs. training time scatter plot for six classifiers on the adult dataset" src="assets/adult_accuracy_vs_time-light.png" width="640">
</picture>

Gradient Boosting reaches the highest accuracy (0.868) in ~5 seconds of
training. SVM and Random Forest both take 6-12x longer to train and land
*lower* on accuracy -- not a trade-off worth making here.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/adult_time_breakdown-dark.png">
  <img alt="Grouped bar chart of training time vs. inference time per classifier on the adult dataset" src="assets/adult_time_breakdown-light.png" width="640">
</picture>

This is the trade-off a single accuracy number hides entirely: kNN "trains"
in 0.09s because it does no real work upfront, then pays for it with a
7-second inference pass -- over 200x slower to serve than Gradient
Boosting's 0.034s. Random Forest is the opposite story: 56 seconds to
train for *worse* accuracy than Gradient Boosting gets in 5.

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
pip install -r requirements-optional.txt  # optional: enables energy/CO2 tracking

python scripts/run_benchmark.py --dataset credit-g
```

This fetches the dataset from OpenML, benchmarks the default set of
classifiers, prints a results table, and writes to `results/` (filenames
are prefixed with the dataset name, so running both datasets doesn't
overwrite either one's output):

- `<dataset>_results.csv` -- the raw metrics table
- `<dataset>_accuracy_vs_time-{light,dark}.png` -- accuracy vs. training time
- `<dataset>_accuracy_vs_memory-{light,dark}.png` -- accuracy vs. peak memory
- `<dataset>_time_breakdown-{light,dark}.png` -- training time vs. inference time per model

Run `python scripts/run_benchmark.py --dataset adult` for a second,
larger dataset with a real mix of numeric and categorical features.

If `codecarbon` isn't installed, or its hardware sensors aren't available
on your machine (common on VMs/CI), the benchmark degrades gracefully --
`energy_kwh` and `co2_kg` come back as `None` rather than failing the run.
Pass `--no-energy` to skip that tracking outright.

## What it measures

| Metric | How |
|---|---|
| `accuracy`, `f1_macro` | held-out test split |
| `train_time_s` | wall-clock time to fit |
| `inference_time_s` | wall-clock time to predict on the test set |
| `peak_memory_mb` | `tracemalloc` peak during fit |
| `energy_kwh`, `co2_kg` | `codecarbon.EmissionsTracker` around fit (optional) |

Every estimator is wrapped in the same preprocessing `Pipeline`
(`StandardScaler` + `OneHotEncoder`) before benchmarking, so the numbers
reflect the full real-world pipeline cost, not just the bare `.fit()` call.

## Datasets

Deliberately real, not `sklearn.datasets.load_iris()` / `load_digits()`:

- **credit-g** -- 1,000 rows, German credit risk (binary)
- **adult** -- ~48,000 rows, income prediction (binary), mixed numeric/categorical

Toy datasets are small and clean enough that every model trains in a few
milliseconds, which erases the cost differences this project exists to
surface.

## Project layout

```
benchmark/
  core.py        # fit/predict + metric measurement for one estimator
  datasets.py     # OpenML loaders + shared preprocessing
  estimators.py   # default estimator set
  plotting.py     # trade-off charts (light/dark, collision/edge-aware labels)
scripts/
  run_benchmark.py  # CLI entry point
tests/
  test_core.py    # fast, synthetic-data unit tests (no network)
results/          # generated CSVs + plots (gitignored, regenerate anytime)
assets/           # a few committed example charts, embedded in this README
prior-attempt/    # source from the earlier academic assignment this project grew out of
```

## Running tests

```bash
pytest
```

Tests use `sklearn.datasets.make_classification` (synthetic, in-memory) so
they run without network access.

## Findings

From an actual run against `adult` (~48K rows, see charts above):

- **Gradient Boosting dominates on this dataset**: highest accuracy (0.868)
  *and* one of the fastest training times (4.8s) -- no trade-off needed.
- **Random Forest is the expensive option that doesn't pay off here**: 56s
  to train (~11.5x Gradient Boosting's) for *lower* accuracy (0.856). SVM
  is the same story at smaller scale: 6x the training time for lower
  accuracy too.
- **kNN's "instant" training is a trap**: 0.09s to fit, but 7.1s to serve
  predictions -- over 200x slower at inference than Gradient Boosting.
  Fine for a one-off batch job, bad for anything latency-sensitive.
- **Peak memory barely differentiates most models** on both datasets tried
  here -- it's dominated by the shared preprocessing step (`OneHotEncoder`
  on `adult`'s categorical columns), not the estimator itself. SVM is the
  one clear outlier (~27% more memory than the rest on `adult`). A model
  that scales memory with the *training set size* it retains (like kNN)
  would likely separate further on a bigger dataset -- worth trying against
  a third, larger dataset if you extend this.

On the smaller `credit-g` (1,000 rows), training times for every model stay
under 1.5 seconds, so the accuracy/cost trade-off is much less dramatic --
which is itself the point: cost differences that are invisible on a toy or
small dataset can dominate at real scale.

## Background

This project revisits the core idea from an earlier academic assignment
comparing ML algorithm efficiency, rebuilt from scratch with real datasets,
actually-measured cost metrics (not qualitative labels), and a proper
benchmarking harness instead of one-off notebooks. The original notebooks
are kept in [`prior-attempt/`](prior-attempt/) for reference.
