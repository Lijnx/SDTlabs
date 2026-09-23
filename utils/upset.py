"""UpSet plots for binary feature tables."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator


def generate_counts(data, include_empty=False):
    """Count exact combinations in a DataFrame of boolean or 0/1 features."""
    if not isinstance(data, pd.DataFrame) or data.empty or data.shape[1] == 0:
        raise ValueError("data must be a non-empty DataFrame with feature columns")
    if not data.columns.is_unique or data.isna().any().any():
        raise ValueError("feature names must be unique and values cannot be missing")
    if not data.isin([0, 1, False, True]).all().all():
        raise ValueError("features must contain only boolean or 0/1 values")

    counts = data.astype(bool).groupby(list(data.columns), sort=False).size()
    if data.shape[1] == 1:
        counts.index = pd.MultiIndex.from_arrays([counts.index], names=data.columns)
    if not include_empty:
        counts = counts[[any(key) for key in counts.index]]
    return counts.rename("count")


def upset_plot(data, orientation="horizontal", sort_by="count", top=None,
               include_empty=False, figsize=None):
    """Plot exact intersections; return (figure, (intersections, matrix, sets))."""
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    if sort_by not in {"count", "degree"}:
        raise ValueError("sort_by must be 'count' or 'degree'")
    if top is not None and (not isinstance(top, int) or isinstance(top, bool) or top < 1):
        raise ValueError("top must be a positive integer")

    if isinstance(data, pd.DataFrame):
        counts = generate_counts(data, include_empty=include_empty)
    elif isinstance(data, pd.Series) and isinstance(data.index, pd.MultiIndex):
        counts = data.copy()
        if (counts.empty or not counts.index.is_unique or counts.isna().any()
                or not pd.api.types.is_integer_dtype(counts) or (counts < 0).any()
                or any(name is None for name in counts.index.names)
                or any(key is None or key not in (0, 1, False, True)
                       for index in counts.index for key in index)):
            raise ValueError("counts must be non-negative integers indexed by binary features")
        counts = counts[counts > 0]
        if not include_empty:
            counts = counts[[any(key) for key in counts.index]]
    else:
        raise ValueError("data must be a binary DataFrame or a MultiIndex count Series")
    if counts.empty:
        raise ValueError("no intersections to display; try include_empty=True")

    combinations = [(tuple(key), int(count)) for key, count in counts.items()]
    if sort_by == "count":
        combinations.sort(key=lambda item: (-item[1], -sum(item[0]), item[0]))
    else:
        combinations.sort(key=lambda item: (-sum(item[0]), -item[1], item[0]))
    combinations = combinations[:top]
    names = [str(name) for name in counts.index.names]
    n, m = len(names), len(combinations)
    set_counts = [sum(int(count) for key, count in counts.items() if key[j])
                  for j in range(n)]
    values = [count for _, count in combinations]
    ink, stripe = "#3d3d3d", "#f4f4f4"

    if orientation == "vertical":
        fig = plt.figure(figsize=figsize or (max(8, .6 * n + 5), max(5, .5 * m + 2)),
                         layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=[max(.8, .2 * n), 3.5],
                                height_ratios=[1.4, max(2.5, .4 * m)])
        sets = fig.add_subplot(grid[0, 0])
        matrix = fig.add_subplot(grid[1, 0], sharex=sets)
        bars = fig.add_subplot(grid[1, 1], sharey=matrix)
        rects = sets.bar(range(n), set_counts, color=ink, width=.7)
        sets.bar_label(rects, padding=3, fontsize=9, rotation=270)
        sets.set(ylabel="Set Size", xlim=(-.5, n - .5),
                 ylim=(0, max(set_counts or [0]) * 1.18 or 1))
        sets.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        sets.tick_params(axis="x", bottom=False, labelbottom=False)
        sets.set_ylabel("Set Size", rotation=270, labelpad=28)
        matrix.set(ylim=(m - .5, -.5), xticks=range(n), xticklabels=names)
        matrix.tick_params(axis="x", top=True, labeltop=True, bottom=False,
                           labelbottom=False, length=0, pad=3, labelsize=9)
        for label in matrix.get_xticklabels():
            label.set(rotation=270, ha="center", va="bottom")
        matrix.tick_params(axis="y", left=False, labelleft=False)
        rects = bars.barh(range(m), values, color=ink, height=.7)
        bars.bar_label(rects, padding=3, fontsize=9)
        bars.set(xlabel="Intersection Size", xlim=(0, max(values) * 1.18),
                 ylim=(m - .5, -.5))
        bars.xaxis.set_major_locator(MaxNLocator(integer=True))
        bars.tick_params(axis="y", left=False, labelleft=False)
        for j in range(0, n, 2):
            matrix.axvspan(j - .5, j + .5, color=stripe, zorder=0)
    else:
        fig = plt.figure(figsize=figsize or (max(8, .55 * m + 4), max(5, .48 * n + 3)),
                         layout="constrained")
        grid = fig.add_gridspec(2, 2,
                                width_ratios=[1.6, max(3, .3 * m)],
                                wspace=.02,
                                height_ratios=[3, max(.75, .12 * n)])
        bars = fig.add_subplot(grid[0, 1])
        matrix = fig.add_subplot(grid[1, 1], sharex=bars)
        sets = fig.add_subplot(grid[1, 0], sharey=matrix)
        rects = bars.bar(range(m), values, color=ink, width=.7)
        bars.bar_label(rects, padding=3, fontsize=9)
        bars.set(ylabel="Intersection Size", xlim=(-.5, m - .5),
                 ylim=(0, max(values) * 1.18))
        bars.yaxis.set_major_locator(MaxNLocator(integer=True))
        bars.tick_params(axis="x", bottom=False, labelbottom=False)
        matrix.set(ylim=(n - .5, -.5), yticks=range(n), yticklabels=names)
        matrix.tick_params(axis="x", bottom=False, labelbottom=False)
        matrix.tick_params(axis="y", length=0, pad=3)
        rects = sets.barh(range(n), set_counts, color=ink, height=.7)
        for j, count in enumerate(set_counts):
            sets.text(count + max(set_counts or [0]) * .02, j, str(count),
                      ha="right", va="center", fontsize=9)
        sets.set(xlabel="Set Size", xlim=(max(set_counts or [0]) * 1.18 or 1, 0),
                 ylim=(n - .5, -.5))
        sets.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        sets.tick_params(axis="x", labelrotation=90)
        sets.tick_params(axis="y", left=False, labelleft=False)
        for j in range(0, n, 2):
            matrix.axhspan(j - .5, j + .5, color=stripe, zorder=0)

    for i, (key, _) in enumerate(combinations):
        active = [j for j, present in enumerate(key) if present]
        if orientation == "vertical":
            matrix.scatter(range(n), [i] * n, s=75, color="#e3e3e3", zorder=2)
            matrix.scatter(active, [i] * len(active), s=75, color=ink, zorder=4)
            if len(active) > 1:
                matrix.plot([min(active), max(active)], [i, i], color=ink, lw=1.5, zorder=3)
        else:
            matrix.scatter([i] * n, range(n), s=75, color="#e3e3e3", zorder=2)
            matrix.scatter([i] * len(active), active, s=75, color=ink, zorder=4)
            if len(active) > 1:
                matrix.plot([i, i], [min(active), max(active)], color=ink, lw=1.5, zorder=3)

    for ax in (bars, matrix, sets):
        ax.spines[["top", "right"]].set_visible(False)
    matrix.spines[["left", "bottom"]].set_visible(False)
    if orientation == "horizontal":
        sets.spines["left"].set_visible(False)
    return fig, (bars, matrix, sets)
