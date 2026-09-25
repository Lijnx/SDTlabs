"""UpSet plots for binary feature tables."""

import math
from numbers import Real

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import SubFigure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

_DEFAULT_CELL_SIZE = 20


def _size_plot(fig, matrix, bars, sets, rows, columns, orientation, element_size):
    """Size the figure by matrix cells, then match marks to their actual size."""
    for _ in range(4):
        fig.canvas.draw()
        if element_size is not None:
            bounds = matrix.get_window_extent()
            dx = columns * element_size / 72 - bounds.width / fig.dpi
            dy = rows * element_size / 72 - bounds.height / fig.dpi
            if max(abs(dx), abs(dy)) > .01:
                position = matrix.get_position()
                fig.set_size_inches(max(5, fig.get_figwidth() + dx / position.width),
                                    max(4, fig.get_figheight() + dy / position.height))
                fig.canvas.draw()

        bounds = matrix.get_window_extent()
        cell_x = 72 * bounds.width / fig.dpi / columns
        cell_y = 72 * bounds.height / fig.dpi / rows
        cell = min(cell_x, cell_y)
        label_size, count_size = max(9, cell * .5), max(9, cell * .45)
        for ax in (bars, matrix, sets):
            for label in (*ax.get_xticklabels(), *ax.get_yticklabels(),
                          ax.xaxis.label, ax.yaxis.label):
                label.set_fontsize(label_size)
            for label in ax.texts:
                label.set_fontsize(count_size)
        dot_size = min(cell * .65, max(_DEFAULT_CELL_SIZE, cell) * .43)
        line_width = min(cell * .12, max(_DEFAULT_CELL_SIZE, cell) * .075)
        for dots in matrix.collections:
            dots.set_sizes([dot_size ** 2])
        for line in matrix.lines:
            line.set_linewidth(line_width)

        bar_x = .7 * min(1, cell / cell_x)
        bar_y = .7 * min(1, cell / cell_y)
        for rect in (sets.patches if orientation == "vertical" else bars.patches):
            center = rect.get_x() + rect.get_width() / 2
            rect.set_width(bar_x)
            rect.set_x(center - bar_x / 2)
        for rect in (bars.patches if orientation == "vertical" else sets.patches):
            center = rect.get_y() + rect.get_height() / 2
            rect.set_height(bar_y)
            rect.set_y(center - bar_y / 2)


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
               include_empty=False, figsize=None, element_size=None, subfig=None):
    """Plot intersections in a new Figure or a supplied SubFigure."""
    if orientation not in {"vertical", "horizontal"}:
        raise ValueError("orientation must be 'vertical' or 'horizontal'")
    if sort_by not in {"count", "degree"}:
        raise ValueError("sort_by must be 'count' or 'degree'")
    if top is not None and (not isinstance(top, int) or isinstance(top, bool) or top < 1):
        raise ValueError("top must be a positive integer")
    if figsize is not None and element_size is not None:
        raise ValueError("choose either figsize or element_size")
    if subfig is not None and not isinstance(subfig, SubFigure):
        raise TypeError("subfig must be a matplotlib SubFigure")
    if subfig is not None and (figsize is not None or element_size is not None):
        raise ValueError("figsize and element_size are controlled by the parent figure when using subfig")
    if element_size is not None and (isinstance(element_size, bool)
                                    or not isinstance(element_size, Real)
                                    or not math.isfinite(element_size) or element_size <= 0):
        raise ValueError("element_size must be a positive number of points")
    if figsize is None and subfig is None:
        element_size = _DEFAULT_CELL_SIZE if element_size is None else element_size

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
    cell = element_size / 72 if element_size is not None else None

    if orientation == "vertical":
        if subfig is None:
            size = figsize if figsize is not None else (
                max(5, (n + 17.5) * cell + 1), max(4, (m + 3.5) * cell + 1))
            fig = plt.figure(figsize=size, layout="constrained")
            fig.get_layout_engine().set(w_pad=.01, h_pad=.01, wspace=0, hspace=0)
        else:
            fig = subfig
        grid = fig.add_gridspec(2, 2, width_ratios=[n, 17.5],
                                height_ratios=[3.5, m], hspace=0)
        sets = fig.add_subplot(grid[0, 0])
        matrix = fig.add_subplot(grid[1, 0], sharex=sets)
        bars = fig.add_subplot(grid[1, 1], sharey=matrix)
        rects = sets.bar(range(n), set_counts, color=ink, width=.7)
        sets.bar_label(rects, padding=3, fontsize=9, rotation=90)
        sets.set(xlim=(-.5, n - .5),
                 ylim=(0, max(set_counts or [0]) * 1.18 or 1))
        sets.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        sets.tick_params(axis="x", bottom=False, labelbottom=False)
        sets.set_ylabel("Set Size", rotation=90, labelpad=4)
        matrix.set(ylim=(m - .5, -.5), xticks=range(n), xticklabels=names)
        matrix.tick_params(axis="x", top=False, labeltop=False, bottom=True,
                           labelbottom=True, length=0, pad=3, labelsize=9)
        for label in matrix.get_xticklabels():
            label.set(rotation=45, ha="right", rotation_mode="anchor")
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
        if subfig is None:
            size = figsize if figsize is not None else (
                max(5, (m + 5.3) * cell + max(1.2, .08 * max(map(len, names)))),
                max(4, (n + max(16, 3 * n)) * cell + .8))
            fig = plt.figure(figsize=size, layout="constrained")
            fig.get_layout_engine().set(w_pad=.01, h_pad=.01, wspace=0, hspace=0)
        else:
            fig = subfig
        grid = fig.add_gridspec(2, 2,
                                width_ratios=[5.3, max(10, m)],
                                wspace=0,
                                height_ratios=[max(16, 3 * n), n])
        bars = fig.add_subplot(grid[0, 1])
        matrix = fig.add_subplot(grid[1, 1], sharex=bars)
        sets = fig.add_subplot(grid[1, 0], sharey=matrix)
        rects = bars.bar(range(m), values, color=ink, width=.7)
        bars.bar_label(rects, padding=3, fontsize=9, rotation=90)
        bars.set(ylabel="Intersection Size", xlim=(-.5, m - .5),
                 ylim=(0, max(values) * 1.18))
        bars.yaxis.set_major_locator(MaxNLocator(integer=True))
        bars.tick_params(axis="x", bottom=False, labelbottom=False)
        matrix.set(ylim=(n - .5, -.5), yticks=range(n), yticklabels=names)
        matrix.tick_params(axis="x", bottom=False, labelbottom=False)
        matrix.tick_params(axis="y", left=False, labelleft=False,
                           right=True, labelright=True, length=0, pad=3)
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
    _size_plot(fig, matrix, bars, sets, m if orientation == "vertical" else n,
               n if orientation == "vertical" else m, orientation, element_size)
    if orientation == "horizontal":
        # The upper left y-axis must not leave a gap between the lower panels.
        position = sets.get_position()
        gap = .05 * fig.dpi / fig.bbox.width
        if subfig is None:
            fig.set_layout_engine(None)
            sets.set_position((matrix.get_position().x0 - position.width - gap,
                               position.y0, position.width, position.height))
        else:
            # Keep the lower labels in the parent layout while positioning Set Size.
            matrix.set_xlabel(" ", labelpad=35)

            def place_sets(ax, renderer):
                matrix_position = matrix.get_position()
                return Bbox.from_bounds(matrix_position.x0 - position.width - gap,
                                        matrix_position.y0, position.width,
                                        matrix_position.height)

            sets.set_axes_locator(place_sets)
        sets.set_in_layout(subfig is None)
    return fig, (bars, matrix, sets)
