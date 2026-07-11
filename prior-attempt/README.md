# Prior attempt

This folder holds the source code from the earlier academic assignment this
project grew out of -- a comparison of a few scikit-learn classifiers using
k-fold cross-validation and grid search, run on sklearn's built-in `digits`
and `iris` toy datasets.

The original `.ipynb` files no longer exist; this code only survived as
screenshots embedded in the appendix of a PDF report. The two notebooks
here are reconstructed from that appendix as faithfully as possible --
every result value (scores, best params, etc.) is transcribed exactly as
it appeared in the source PDF. A couple of purely illustrative print-outs
(a full DataFrame dump of the iris dataset, an object's `dir()` listing)
were abbreviated, since they added length without insight and weren't
fully legible in the scan.

## Why this is here

For contrast, mostly. The top-level `ml-tradeoff-benchmark/` project
rebuilds the same underlying idea -- comparing classifiers -- on real,
non-toy datasets, with actually-measured cost metrics (wall-clock time,
memory, optional energy) instead of just an accuracy score, and as a
reusable benchmarking tool rather than one-off notebook cells.

- `k-fold.ipynb` -- Logistic Regression / SVM / Random Forest on `digits`,
  comparing a manual `KFold` split against `StratifiedKFold` and
  `cross_val_score`.
- `grid-search.ipynb` -- manual hyperparameter search vs. `GridSearchCV`
  vs. `RandomizedSearchCV` on `iris`, then comparing three different model
  families each with their own hyperparameter grid.
