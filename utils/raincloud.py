"""Raincloud plots with shared densities and separate observation rows."""

from collections.abc import Mapping
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import SubFigure
from matplotlib.patches import Rectangle


def _density(values, grid):
    """Gaussian KDE with a fallback bandwidth for constant samples."""
    if len(values) == 1:
        bandwidth = (grid[-1] - grid[0]) / 30
    else:
        bandwidth = 1.06 * np.std(values, ddof=1) * len(values) ** (-.2)
        if bandwidth == 0:
            bandwidth = (grid[-1] - grid[0]) / 30
    distances = (grid[:, None] - values) / bandwidth
    return np.exp(-.5 * distances ** 2).mean(axis=1) / (bandwidth * np.sqrt(2 * np.pi))


def raincloud_plot(data, *, orientation="horizontal", metrics="quantile",
                   colors=None, figsize=None, coverage=.95, seed=0, subfig=None):
    """Plot one sample or a label-to-sample mapping; return ``(fig, ax)``.

    ``metrics='quantile'`` draws median, IQR and full range. ``'spread'``
    draws mean, mean ± sample standard deviation and an approximate central
    observation interval under a normal model. Missing values are omitted.
    ``subfig`` draws into a SubFigure and is returned in place of a new Figure.
    """
    if orientation not in {"horizontal", "vertical"}:
        raise ValueError("orientation must be 'horizontal' or 'vertical'")
    if metrics not in {"quantile", "spread"}:
        raise ValueError("metrics must be 'quantile' or 'spread'")
    if not 0 < coverage < 1:
        raise ValueError("coverage must be between 0 and 1")
    if subfig is not None and not isinstance(subfig, SubFigure):
        raise TypeError("subfig must be a matplotlib SubFigure")
    if subfig is not None and figsize is not None:
        raise ValueError("figsize is controlled by the parent figure when using subfig")

    groups = data if isinstance(data, Mapping) else {"Данные": data}
    if not groups:
        raise ValueError("data must contain at least one sample")
    samples = {}
    for label, sample in groups.items():
        values = np.asarray(sample, dtype=float).ravel()
        if np.isinf(values).any():
            raise ValueError("samples must contain finite values or missing values")
        values = values[~np.isnan(values)]
        if not len(values):
            raise ValueError(f"sample {label!r} has no observations")
        samples[str(label)] = values

    summaries = []
    z = NormalDist().inv_cdf((1 + coverage) / 2)
    for values in samples.values():
        if metrics == "quantile":
            left, center, right = np.quantile(values, [.25, .5, .75])
            whiskers = (values.min(), values.max())
        else:
            center = values.mean()
            std = np.std(values, ddof=1) if len(values) > 1 else 0
            left, right = center - std, center + std
            whiskers = (center - z * std, center + z * std)
        summaries.append((left, center, right, whiskers))

    count = len(samples)
    if subfig is None:
        if figsize is None:
            figsize = (9, max(3, 1.7 + .7 * count)) if orientation == "horizontal" else (
                max(4.5, 1.7 + .7 * count), 7)
        fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig, ax = subfig, subfig.subplots()
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    low = min(v.min() for v in samples.values())
    high = max(v.max() for v in samples.values())
    low = min(low, *(summary[3][0] for summary in summaries))
    high = max(high, *(summary[3][1] for summary in summaries))
    padding = (high - low or max(abs(low) * .1, 1)) * .05
    grid = np.linspace(low - padding, high + padding, 256)
    densities = [_density(v, grid) for v in samples.values()]
    maximum = max(d.max() for d in densities)
    rng = np.random.default_rng(seed)
    horizontal = orientation == "horizontal"
    scatter_marks = []
    label_colors = []

    def line(start, end, level, **style):
        if horizontal:
            ax.plot([start, end], [level, level], **style)
        else:
            ax.plot([level, level], [start, end], **style)

    scatter_levels = [-.2 - .32 * i for i in range(count)]
    box_levels = [-.2 - .32 * count - .32 * i for i in range(count)]
    for i, ((label, values), density, summary) in enumerate(
            zip(samples.items(), densities, summaries)):
        color = colors[label] if isinstance(colors, Mapping) else (
            colors[i] if colors is not None else palette[i % len(palette)])
        label_colors.append(color)
        height = density / maximum * .88
        if horizontal:
            ax.fill_between(grid, 0, height, color=color, alpha=.2, zorder=1)
            ax.plot(grid, height, color=color, lw=2.5, label=label, zorder=3)
        else:
            ax.fill_betweenx(grid, 0, height, color=color, alpha=.2, zorder=1)
            ax.plot(height, grid, color=color, lw=2.5, label=label, zorder=3)

        rain = scatter_levels[i]
        jitter = rng.uniform(-.08, .08, len(values))
        alpha = float(np.clip(.85 * (40 / len(values)) ** .3, .2, .75))
        diameter = float(np.clip(12 * np.sqrt(30 / len(values)), 1.5, 5))
        x, y = (values, rain + jitter) if horizontal else (rain + jitter, values)
        scatter_marks.append((ax.scatter(x, y, color=color, alpha=alpha,
                                         s=diameter ** 2, linewidths=0, zorder=2), diameter))

        box = box_levels[i]
        left, center, right, whiskers = summary
        if horizontal:
            ax.add_patch(Rectangle((left, box - .095), right - left, .19,
                                   facecolor=color, edgecolor=color, alpha=.25, zorder=4))
        else:
            ax.add_patch(Rectangle((box - .095, left), .19, right - left,
                                   facecolor=color, edgecolor=color, alpha=.25, zorder=4))
        line(*whiskers, box, color=color, lw=1.5, zorder=5)
        for end in whiskers:
            if horizontal:
                ax.plot([end, end], [box - .065, box + .065], color=color, lw=1.5, zorder=5)
            else:
                ax.plot([box - .065, box + .065], [end, end], color=color, lw=1.5, zorder=5)
        if horizontal:
            ax.plot([center, center], [box - .095, box + .095], color=color, lw=2.2, zorder=6)
        else:
            ax.plot([box - .095, box + .095], [center, center], color=color, lw=2.2, zorder=6)

    levels = scatter_levels + box_levels
    names = list(samples)
    prefix = [f"{name}: " for name in names] if count > 1 else [""]
    labels = ([f"{part}n = {len(values)}"
               for part, values in zip(prefix, samples.values())]
              + [f"{part}{'med' if metrics == 'quantile' else 'avg'} = {summary[1]:.3g}"
                 for part, summary in zip(prefix, summaries)])
    lower = box_levels[-1] - .22
    if horizontal:
        ax.set(xlim=(grid[0], grid[-1]), ylim=(lower, 1.05),
               yticks=levels, yticklabels=labels)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    else:
        ax.set(ylim=(grid[0], grid[-1]), xlim=(lower, 1.05),
               xticks=levels, xticklabels=labels)
        ax.spines[["top", "right", "bottom"]].set_visible(False)
        ax.tick_params(axis="x", length=0, labelrotation=45)
    for tick, color in zip(ax.get_yticklabels() if horizontal else ax.get_xticklabels(),
                           label_colors * 2):
        tick.set_color(color)
    if count > 1:
        ax.legend(frameon=False, loc="upper right" if horizontal else "upper left")

    fig.canvas.draw()
    extent = ax.get_window_extent()
    lane_points = (extent.height if horizontal else extent.width) * 72 / fig.dpi * .32 / (
        1.05 - lower)
    for collection, diameter in scatter_marks:
        collection.set_sizes([min(diameter, lane_points * .25) ** 2])
    return fig, ax
