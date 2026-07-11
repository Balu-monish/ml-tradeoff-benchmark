"""Trade-off visualizations for benchmark results.

Design choices (see the project's dataviz notes for the full rationale):

- Each estimator gets a fixed categorical color, assigned by its position in
  `_CATEGORICAL_ORDER` -- not by sorted rank in whatever DataFrame is passed
  in -- so the same model is always the same color across every chart and
  every dataset run.
- Every mark carries a direct text label in ink (never colored text), so
  identity never depends on color alone.
- Light and dark variants of every chart are rendered from the same
  validated palette, so a README can embed both via a <picture> tag and
  match the reader's OS theme instead of showing a jarring white box in
  dark mode.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Fixed draw order + color assignment. Extend this (and the matching entries
# in _THEMES/_LABELS below) if you add estimators in estimators.py.
_CATEGORICAL_ORDER = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosting",
    "svm_rbf",
    "knn",
]

_LABELS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "svm_rbf": "SVM (RBF)",
    "knn": "kNN",
}

_THEMES = {
    "light": dict(
        surface="#fcfcfb",
        ink="#0b0b0b",
        ink_secondary="#52514e",
        muted="#898781",
        grid="#e1e0d9",
        axis="#c3c2b7",
        categorical={
            "logistic_regression": "#2a78d6",  # blue
            "decision_tree": "#1baf7a",  # aqua
            "random_forest": "#eda100",  # yellow
            "gradient_boosting": "#008300",  # green
            "svm_rbf": "#4a3aa7",  # violet
            "knn": "#e34948",  # red
        },
    ),
    "dark": dict(
        surface="#1a1a19",
        ink="#ffffff",
        ink_secondary="#c3c2b7",
        muted="#898781",
        grid="#2c2c2a",
        axis="#383835",
        categorical={
            "logistic_regression": "#3987e5",
            "decision_tree": "#199e70",
            "random_forest": "#c98500",
            "gradient_boosting": "#008300",
            "svm_rbf": "#9085e9",
            "knn": "#e66767",
        },
    ),
}


def _style_axes(ax, theme: dict) -> None:
    ax.set_facecolor(theme["surface"])
    ax.figure.set_facecolor(theme["surface"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(theme["axis"])
        ax.spines[spine].set_linewidth(1)
    ax.tick_params(colors=theme["muted"], labelsize=9, length=0)
    # NOTE: titles are set via ax.set_title(..., loc="left", color=...) at the
    # call site, not here -- loc="left" uses a distinct Text object from the
    # default `ax.title`, so pre-styling `ax.title` here would silently not
    # apply to it.
    ax.xaxis.label.set_color(theme["ink_secondary"])
    ax.yaxis.label.set_color(theme["ink_secondary"])


def _ordered_rows(df: pd.DataFrame):
    """Yield (name, row) pairs in the fixed categorical order, skipping any
    estimator name the palette doesn't know about (falls back to muted)."""
    by_name = {row["name"]: row for _, row in df.iterrows()}
    for name in _CATEGORICAL_ORDER:
        if name in by_name:
            yield name, by_name[name]
    for name, row in by_name.items():
        if name not in _CATEGORICAL_ORDER:
            yield name, row


# Candidate label offsets (dx, dy in points, plus horizontal alignment),
# tried in order until one both (a) stays within the figure and (b) doesn't
# collide with an already-placed label. Upper-right first (the common case),
# then progressively further below, then flipped to the left of the point
# (right-aligned) for points sitting near the right edge. Needed because two
# estimators landing at (near-)identical metrics -- e.g. tied accuracy, see
# the peak-memory chart where memory barely varies across models on a small
# dataset -- and points sitting near the axes edge are both common enough
# that label placement can't just assume the default upper-right offset fits.
_LABEL_OFFSET_CANDIDATES = [
    (8, 6, "left"),
    (8, -16, "left"),
    (8, -30, "left"),
    (-10, -30, "right"),
    (-10, 6, "right"),
]


def _boxes_overlap(a, b) -> bool:
    return a.x0 < b.x1 and a.x1 > b.x0 and a.y0 < b.y1 and a.y1 > b.y0


def _place_labels(ax, points: list[tuple[float, float, str]], theme: dict) -> None:
    """Direct-label each (x, y, text) point, choosing among a few candidate
    offsets so labels neither overlap each other nor run off the edge of the
    figure.

    Tries each candidate by actually drawing it and measuring its real
    rendered extent (`get_window_extent`) rather than guessing a fixed label
    size -- a fixed-width guess undercounts long labels like "Gradient
    Boosting" relative to short ones like "kNN" and lets exactly the
    collisions this function exists to prevent slip through.
    """
    fig = ax.figure
    canvas = fig.canvas
    canvas.draw()
    renderer = canvas.get_renderer()
    fig_box = fig.bbox
    placed_boxes = []

    for x, y, text in points:
        chosen_artist, chosen_box = None, None
        for candidate_index, (dx, dy, ha) in enumerate(_LABEL_OFFSET_CANDIDATES):
            # The default (index 0) offset sits right against the marker, so
            # it needs no leader line. Every fallback candidate exists
            # *because* the default spot was taken -- in a crowded cluster
            # the label can end up several markers away from its own point,
            # so draw a thin leader line back to it rather than leave the
            # reader to guess which label is whose.
            arrowprops = None if candidate_index == 0 else dict(arrowstyle="-", color=theme["muted"], lw=1, shrinkB=6)
            artist = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9,
                color=theme["ink"],
                ha=ha,
                arrowprops=arrowprops,
            )
            box = artist.get_window_extent(renderer=renderer)
            within_bounds = box.x0 >= fig_box.x0 + 4 and box.x1 <= fig_box.x1 - 4
            collides = any(_boxes_overlap(box, placed) for placed in placed_boxes)
            if within_bounds and not collides:
                chosen_artist, chosen_box = artist, box
                break
            artist.remove()

        if chosen_artist is None:
            # No candidate cleared both checks (crowded chart) -- keep the
            # last attempt, with a leader line, rather than dropping the
            # label entirely.
            dx, dy, ha = _LABEL_OFFSET_CANDIDATES[-1]
            chosen_artist = ax.annotate(
                text,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9,
                color=theme["ink"],
                ha=ha,
                arrowprops=dict(arrowstyle="-", color=theme["muted"], lw=1, shrinkB=6),
            )
            chosen_box = chosen_artist.get_window_extent(renderer=renderer)

        placed_boxes.append(chosen_box)


def _declutter_x(ax, xs: list[float], ys: list[float], min_px: float = 22.0) -> list[float]:
    """If two or more points would render at (near-)identical pixel
    positions -- e.g. two estimators tied on both accuracy and the cost
    metric being plotted, which does happen (see the peak-memory chart,
    where SVM and Random Forest land within a rounding error of each
    other) -- separate their markers with a small symmetric nudge along x
    (the cost axis) only. y is never touched: it's the quality metric
    (accuracy), and a tie there *is* the trade-off story these charts
    exist to tell, so it must never be hidden by one marker sitting on
    top of another. Returns marker x-positions in data coordinates,
    nudged only where necessary.
    """
    fig = ax.figure
    fig.canvas.draw()
    pixels = [ax.transData.transform((x, y)) for x, y in zip(xs, ys)]

    groups: list[list[int]] = []
    for i, (x_px, y_px) in enumerate(pixels):
        for group in groups:
            gx, gy = pixels[group[0]]
            if abs(x_px - gx) < min_px and abs(y_px - gy) < min_px:
                group.append(i)
                break
        else:
            groups.append([i])

    new_xs = list(xs)
    inv = ax.transData.inverted()
    for group in groups:
        if len(group) < 2:
            continue
        center_px = pixels[group[0]][0]
        spread = min_px * 1.3
        step = spread / (len(group) - 1)
        for rank, idx in enumerate(group):
            target_px = (center_px - spread / 2 + step * rank, pixels[idx][1])
            new_xs[idx], _ = inv.transform(target_px)
    return new_xs


def _scatter_tradeoff(
    df: pd.DataFrame, x: str, y: str, xlabel: str, ylabel: str, title: str, mode: str, out_path: Path
) -> Path:
    theme = _THEMES[mode]
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    _style_axes(ax, theme)
    ax.grid(True, color=theme["grid"], linewidth=1, zorder=0)
    ax.set_axisbelow(True)

    rows = list(_ordered_rows(df))
    xs = [row[x] for _, row in rows]
    ys = [row[y] for _, row in rows]

    # Establish the real data range first (invisibly) so scale/margins are
    # correct, then compute decluttered marker positions against that.
    ax.scatter(xs, ys, s=0)
    if x in ("train_time_s", "peak_memory_mb"):
        ax.set_xscale("log")
    # Give direct labels room to sit beside edge points without clipping or
    # being forced so far sideways they read as belonging to a neighboring
    # point. `_place_labels` below is a second line of defense for label
    # collisions this margin doesn't happen to cover, not a substitute for
    # having space in the first place.
    ax.margins(x=0.32, y=0.12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=12, color=theme["ink"])
    fig.tight_layout()

    plot_xs = _declutter_x(ax, xs, ys)
    for (name, row), plot_x in zip(rows, plot_xs):
        color = theme["categorical"].get(name, theme["muted"])
        ax.scatter(plot_x, row[y], s=130, color=color, edgecolors=theme["surface"], linewidths=2, zorder=3)

    points = [(plot_x, row[y], _LABELS.get(name, name)) for (name, row), plot_x in zip(rows, plot_xs)]
    _place_labels(ax, points, theme)

    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _time_breakdown(df: pd.DataFrame, mode: str, out_path: Path) -> Path:
    """Grouped bar chart: training time vs. inference time per estimator, on
    a shared log-scaled seconds axis. This is the chart that actually shows
    the "cheap to train, expensive to serve" trade-off (e.g. kNN) that a
    single accuracy number hides.
    """
    theme = _THEMES[mode]
    rows = list(_ordered_rows(df))
    names = [name for name, _ in rows]
    y_pos = list(range(len(rows)))
    bar_h = 0.32

    fig, ax = plt.subplots(figsize=(6.8, 4.6), dpi=150)
    _style_axes(ax, theme)
    ax.set_xscale("log")
    ax.grid(True, axis="x", color=theme["grid"], linewidth=1, zorder=0)
    ax.set_axisbelow(True)

    train_color = theme["categorical"]["logistic_regression"]  # blue = training
    infer_color = theme["categorical"]["knn"]  # red = inference

    train_bars = ax.barh(
        [p + bar_h / 2 for p in y_pos],
        [row["train_time_s"] for _, row in rows],
        height=bar_h,
        color=train_color,
        label="Training time",
        zorder=3,
    )
    infer_bars = ax.barh(
        [p - bar_h / 2 for p in y_pos],
        [row["inference_time_s"] for _, row in rows],
        height=bar_h,
        color=infer_color,
        label="Inference time",
        zorder=3,
    )

    for bars in (train_bars, infer_bars):
        for bar in bars:
            width = bar.get_width()
            ax.annotate(
                f"{width:.3g}s",
                (width, bar.get_y() + bar.get_height() / 2),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=theme["ink_secondary"],
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([_LABELS.get(name, name) for name in names], color=theme["ink"])
    ax.set_xlabel("Seconds (log scale)")
    ax.set_title(
        "Training Time vs. Inference Time", fontsize=12, fontweight="bold", loc="left", pad=12, color=theme["ink"]
    )
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(theme["ink_secondary"])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_tradeoffs(df: pd.DataFrame, out_dir: Path, prefix: str = "") -> list[Path]:
    """Render every chart in both light and dark variants into `out_dir`.

    `prefix` (typically the dataset name) is prepended to every filename so
    that running the benchmark against more than one dataset doesn't
    silently overwrite the previous run's charts -- only the CSV used to
    get this treatment before, which meant e.g. running `--dataset adult`
    after `--dataset credit-g` clobbered credit-g's plots with no warning.
    Returns the list of file paths written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_" if prefix else ""
    paths: list[Path] = []
    for mode in ("light", "dark"):
        paths.append(
            _scatter_tradeoff(
                df,
                "train_time_s",
                "accuracy",
                "Training time, seconds (log scale)",
                "Accuracy",
                "Accuracy vs. Training Time",
                mode,
                out_dir / f"{stem}accuracy_vs_time-{mode}.png",
            )
        )
        paths.append(
            _scatter_tradeoff(
                df,
                "peak_memory_mb",
                "accuracy",
                "Peak memory, MB (log scale)",
                "Accuracy",
                "Accuracy vs. Peak Memory",
                mode,
                out_dir / f"{stem}accuracy_vs_memory-{mode}.png",
            )
        )
        paths.append(_time_breakdown(df, mode, out_dir / f"{stem}time_breakdown-{mode}.png"))
    return paths
