"""Raincloud plots with shared densities and separate observation rows."""

from collections.abc import Mapping
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import SubFigure
from matplotlib.patches import Rectangle

from ._style import BASE_STYLE, auto, merge_style, sample_colors, style_axes


RAINCLOUD_STYLE = {
    'center': 'median', 'box': 'iqr', 'whiskers': 'range',
    **BASE_STYLE, 'orientation': 'horizontal', 'colors': None,
    'density_width': 2.5, 'density_alpha': .2, 'density_height': .88,
    'scatter_size': None, 'scatter_alpha': None, 'scatter_marker': 'o', 'jitter': .08,
    'box_alpha': .25, 'box_width': 1, 'box_height': .19,
    'whisker_width': 1.5, 'center_width': 2.2, 'row_gap': .32,
    'show_stats': True, 'value_format': '.3g', 'label_rotation': None,
    'legend': None, 'legend_size': 10, 'legend_location': None,
}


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


def _interval(values, metric, center_fn, coverage, confidence, n_bootstrap, rng):
    """Return summary bounds; percentile bootstrap estimates the selected center."""
    if metric == 'iqr':
        return np.quantile(values, [.25, .75])
    if metric == 'range':
        return values.min(), values.max()
    if metric == 'std':
        mean = values.mean()
        std = np.std(values, ddof=1) if len(values) > 1 else 0
        return mean - std, mean + std
    if metric == 'percentile':
        return np.quantile(values, [(1 - coverage) / 2, (1 + coverage) / 2])
    estimates = np.empty(n_bootstrap)
    for start in range(0, n_bootstrap, 256):
        size = min(256, n_bootstrap - start)
        samples = rng.choice(values, size=(size, len(values)), replace=True)
        estimates[start:start + size] = center_fn(samples, axis=1)
    return np.quantile(estimates, [(1 - confidence) / 2, (1 + confidence) / 2])


def raincloud_plot(data, *, coverage=.95, confidence=.95, n_bootstrap=2000, seed=0,
                   style=None, subfig=None):
    """Plot samples; return ``(fig, ax)``. Appearance overrides RAINCLOUD_STYLE.

    STYLE selects center (median/mean); box and whiskers independently accept
    iqr/std/range/percentile/ci. SD is centered on the mean. Coverage controls
    empirical observation intervals; confidence controls percentile bootstrap
    CIs of the selected center. Seed reproduces bootstrap and jitter independently.
    Missing values are omitted.
    None scatter size/alpha enables adaptation; explicit values are never resized.
    A supplied SubFigure controls the figure size, overriding style['figsize'].
    """
    options = merge_style(RAINCLOUD_STYLE, style)
    horizontal = options['orientation'] == 'horizontal'
    intervals = {'iqr', 'std', 'range', 'percentile', 'ci'}
    for name, choices in {'center': {'median', 'mean'}, 'box': intervals,
                          'whiskers': intervals}.items():
        if options[name] not in choices:
            raise ValueError(f'{name} must be one of {sorted(choices)}')
    if not 0 < coverage < 1:
        raise ValueError('coverage must be between 0 and 1')
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral) or n_bootstrap < 1:
        raise ValueError('n_bootstrap must be a positive integer')
    if options['row_gap'] <= 0 or options['density_height'] <= 0 or options['box_height'] <= 0:
        raise ValueError('row_gap, density_height and box_height must be positive')
    if options['jitter'] < 0:
        raise ValueError('jitter cannot be negative')
    if subfig is not None and not isinstance(subfig, SubFigure):
        raise TypeError('subfig must be a matplotlib SubFigure')

    groups = data if isinstance(data, Mapping) else {'Данные': data}
    if not groups:
        raise ValueError('data must contain at least one sample')
    samples = {}
    for label, sample in groups.items():
        values = np.asarray(sample, dtype=float).ravel()
        if np.isinf(values).any():
            raise ValueError('samples must contain finite values or missing values')
        values = values[~np.isnan(values)]
        if not len(values):
            raise ValueError(f'sample {label!r} has no observations')
        samples[str(label)] = values

    summaries = []
    bootstrap_rng = np.random.default_rng(seed)
    center_fn = np.median if options['center'] == 'median' else np.mean
    for values in samples.values():
        bounds = {metric: _interval(values, metric, center_fn, coverage, confidence,
                                    n_bootstrap, bootstrap_rng)
                  for metric in dict.fromkeys([options['box'], options['whiskers']])}
        center = center_fn(values)
        left, right = bounds[options['box']]
        whiskers = bounds[options['whiskers']]
        summaries.append((left, center, right, whiskers))

    count = len(samples)
    if subfig is None:
        size = auto(options['figsize'], (9, max(3, 1.7 + .7 * count)) if horizontal else
                    (max(4.5, 1.7 + .7 * count), 7))
        fig, ax = plt.subplots(figsize=size, layout='constrained')
    else:
        fig, ax = subfig, subfig.subplots()
    colors = sample_colors(samples, options['colors'])
    low = min(*(v.min() for v in samples.values()),
              *(min(s[0], s[1], s[3][0]) for s in summaries))
    high = max(*(v.max() for v in samples.values()),
               *(max(s[1], s[2], s[3][1]) for s in summaries))
    padding = (high - low or max(abs(low) * .1, 1)) * .05
    grid = np.linspace(low - padding, high + padding, 256)
    densities = [_density(v, grid) for v in samples.values()]
    maximum = max(d.max() for d in densities)
    rng = np.random.default_rng(seed)
    scatter_marks = []

    def position(x, y):
        return (x, y) if horizontal else (y, x)

    scatter_levels = [-options['row_gap'] * (.625 + i) for i in range(count)]
    box_levels = [-options['row_gap'] * (.625 + count + i) for i in range(count)]
    half = options['box_height'] / 2
    cap = options['box_height'] * .065 / .19
    fill = ax.fill_between if horizontal else ax.fill_betweenx
    for (label, values), density, summary, color, rain, box in zip(
            samples.items(), densities, summaries, colors, scatter_levels, box_levels):
        height = density / maximum * options['density_height']
        fill(grid, 0, height, color=color, alpha=options['density_alpha'], zorder=1)
        ax.plot(*position(grid, height), color=color, lw=options['density_width'],
                label=label, zorder=3)
        jitter = rng.uniform(-options['jitter'], options['jitter'], len(values))
        alpha = auto(options['scatter_alpha'], float(np.clip(.85 * (40 / len(values)) ** .3, .2, .75)))
        diameter = float(np.clip(12 * np.sqrt(30 / len(values)), 1.5, 5))
        dots = ax.scatter(*position(values, rain + jitter), color=color, alpha=alpha,
                          s=auto(options['scatter_size'], diameter ** 2),
                          marker=options['scatter_marker'], linewidths=0, zorder=2)
        scatter_marks.append((dots, diameter))

        left, center, right, whiskers = summary
        ax.add_patch(Rectangle(position(left, box - half),
                               *position(right - left, options['box_height']),
                               facecolor=color, edgecolor=color, alpha=options['box_alpha'],
                               linewidth=options['box_width'], zorder=4))
        ax.plot(*position(whiskers, [box, box]), color=color,
                lw=options['whisker_width'], zorder=5)
        for end in whiskers:
            ax.plot(*position([end, end], [box - cap, box + cap]), color=color,
                    lw=options['whisker_width'], zorder=5)
        ax.plot(*position([center, center], [box - half, box + half]), color=color,
                lw=options['center_width'], zorder=6)

    levels = scatter_levels + box_levels
    labels = list(samples) * 2
    if options['show_stats']:
        prefix = [f'{name}: ' for name in samples] if count > 1 else ['']
        center_name = 'med' if options['center'] == 'median' else 'avg'
        labels = ([f'{part}n = {len(values)}' for part, values in zip(prefix, samples.values())]
                  + [f"{part}{center_name} = {s[1]:{options['value_format']}}"
                     for part, s in zip(prefix, summaries)])
    lower = min(box_levels[-1] - half, scatter_levels[-1] - options['jitter']) - .125
    upper = options['density_height'] + .17
    if horizontal:
        ax.set(xlim=(grid[0], grid[-1]), ylim=(lower, upper), yticks=levels, yticklabels=labels)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        lane_axis = 'y'
    else:
        ax.set(ylim=(grid[0], grid[-1]), xlim=(lower, upper), xticks=levels, xticklabels=labels)
        ax.spines[['top', 'right', 'bottom']].set_visible(False)
        lane_axis = 'x'
    style_axes(ax, options, grid_axis='x' if horizontal else 'y')
    ax.tick_params(axis=lane_axis, length=0,
                   labelrotation=auto(options['label_rotation'], 0 if horizontal else 45))
    for tick, color in zip(ax.get_yticklabels() if horizontal else ax.get_xticklabels(), colors * 2):
        tick.set_color(color)
    if auto(options['legend'], count > 1):
        ax.legend(frameon=False, loc=auto(options['legend_location'],
                                        'upper right' if horizontal else 'upper left'),
                  prop={'family': options['font_family'], 'size': options['legend_size']})

    if options['scatter_size'] is None:
        fig.canvas.draw()
        extent = ax.get_window_extent()
        lane_points = (extent.height if horizontal else extent.width) * 72 / fig.dpi * options['row_gap'] / (
            upper - lower)
        for dots, diameter in scatter_marks:
            dots.set_sizes([min(diameter, lane_points * .25) ** 2])
    return fig, ax
