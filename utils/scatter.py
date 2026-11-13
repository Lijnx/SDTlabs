"""Scatter-графики с регрессиями, готовыми слоями и геометрией классов."""

from collections.abc import Mapping
from numbers import Integral
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from scipy.stats import t

from ._style import BASE_STYLE, draw_legend, merge_style, sample_colors, style_axes


SCATTER_STYLE = {
    **BASE_STYLE, 'figsize': (6, 6), 'colors': None, 'markers': 'o',
    'point_size': 20, 'alpha': .6, 'edge_color': 'none', 'edge_width': 0,
    'show_regression': False, 'regression_color': None,
    'regression_width': 2, 'regression_style': '-',
    'show_confidence': False, 'confidence_color': None,
    'confidence_alpha': .2, 'confidence_width': .8, 'confidence_style': '-',
    'show_prediction': False, 'prediction_color': None,
    'prediction_alpha': .1, 'prediction_width': .8, 'prediction_style': '--',
    'xlim': None, 'ylim': None, 'share_limits': True,
    'xlabel': None, 'ylabel': None, 'major_step': None, 'minor_divisions': 2,
    'grid': True, 'level': None, 'level_axis': 'y', 'level_color': '#777777',
    'level_alpha': .7, 'level_width': 1, 'level_style': '--', 'level_label': None,
    'legend': True, 'legend_size': 9, 'legend_location': 'best', 'legend_labels': None,
    'group_labels': None, 'deduplicate': False,
    'line_colors': None, 'line_styles': None, 'line_width': 2.2,
    'highlight_color': '#3671a8', 'highlight_marker': '*', 'highlight_size': 13,
    'highlight_edge_color': 'black', 'highlight_edge_width': .7,
    'highlight_annotate': False, 'highlight_label_size': 9,
    'show_centers': False, 'connect_centers': False, 'show_midpoint': False,
    'show_total_center': False, 'center_marker': 'X', 'center_size': 10,
    'connection_color': 'black', 'connection_width': 2.5,
    'midpoint_color': '#ffe082', 'midpoint_size': 7,
    'total_center_color': '#a879c1', 'total_center_size': 12,
}


def _limit(value, name):
    if value is None:
        return None
    bounds = np.asarray(value, dtype=float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError(f'{name} must contain two increasing finite bounds, or None')
    return tuple(bounds)


def _sync_limits(ax, bounds, options):
    """Pool only scatter axes in the root Figure; retain each panel's own extent."""
    previous = getattr(ax, '_sdt_scatter', None)
    if previous is not None:
        bounds = [(min(old[0], new[0]), max(old[1], new[1]))
                  for old, new in zip(previous['bounds'], bounds)]
    current = {'bounds': bounds, 'limits': [options['xlim'], options['ylim']],
               'share': options['share_limits']}
    peers = [(other, other._sdt_scatter) for other in ax.get_figure(root=True).axes
             if other is not ax and hasattr(other, '_sdt_scatter')
             and other._sdt_scatter['share']] if current['share'] else []
    peers.append((ax, current))
    limits = []
    for dim, name in enumerate(['xlim', 'ylim']):
        fixed = [record['limits'][dim] for _, record in peers if record['limits'][dim] is not None]
        if fixed and any(value != fixed[0] for value in fixed[1:]):
            raise ValueError(f'conflicting {name} in shared panels; use common bounds or share_limits=False')
        lo = min(record['bounds'][dim][0] for _, record in peers)
        hi = max(record['bounds'][dim][1] for _, record in peers)
        pad = .05 * (hi - lo or max(abs(lo), 1))
        limits.append(fixed[0] if fixed else (lo - pad, hi + pad))
    ax._sdt_scatter = current
    for other, _ in peers:
        other.set(xlim=limits[0], ylim=limits[1])


def _regression(x, y, confidence, intervals):
    """Centered least squares; pointwise Student-t mean and observation intervals."""
    dx = x - x.mean()
    sxx = dx @ dx
    if len(x) < 2 or sxx == 0:
        return None
    slope = dx @ (y - y.mean()) / sxx
    grid = np.linspace(x.min(), x.max(), 201)
    fitted = y.mean() + slope * (grid - x.mean())
    mean_half = prediction_half = None
    if intervals and len(x) > 2:
        residual = y - (y.mean() + slope * dx)
        variance = (residual @ residual) / (len(x) - 2)
        leverage = 1 / len(x) + (grid - x.mean()) ** 2 / sxx
        critical = t.ppf((1 + confidence) / 2, len(x) - 2)
        mean_half = critical * np.sqrt(variance * leverage)
        prediction_half = critical * np.sqrt(variance * (1 + leverage))
    return grid, fitted, mean_half, prediction_half


def scatter_plot(x, y, *, groups=None, confidence=.95, style=None, ax=None,
                 lines=None, highlights=None):
    """Показать парные наблюдения и дополнительные слои; вернуть (fig, ax).

    Пропуски исключаются попарно. OLS и поточечные интервалы считаются по классам.
    share_limits объединяет диапазоны scatter-панелей родительской фигуры.
    lines задает готовые линии, highlights - выделенные точки.
    deduplicate влияет только на маркеры, но не на регрессии и центры.
    """
    options = merge_style(SCATTER_STYLE, style)
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    for name in ['xlim', 'ylim']:
        options[name] = _limit(options[name], name)
    if options['major_step'] is not None and not (
            np.isfinite(options['major_step']) and options['major_step'] > 0):
        raise ValueError('major_step must be positive and finite, or None')
    if not isinstance(options['minor_divisions'], Integral) or options['minor_divisions'] < 1:
        raise ValueError('minor_divisions must be a positive integer')
    if options['level_axis'] not in {'x', 'y'}:
        raise ValueError('level_axis must be x or y')
    if options['level'] is not None and not np.isfinite(options['level']):
        raise ValueError('level must be finite, or None')
    xlabel = options['xlabel'] or getattr(x, 'name', None) or 'x'
    ylabel = options['ylabel'] or getattr(y, 'name', None) or 'y'
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError('x and y must be 1D arrays of equal length')
    if np.isinf(x).any() or np.isinf(y).any():
        raise ValueError('coordinates must be finite or NaN')
    labels = np.repeat('Данные', len(x)) if groups is None else np.asarray(groups)
    if labels.shape != x.shape:
        raise ValueError('groups must have the same 1D shape as x and y')
    valid = np.isfinite(x) & np.isfinite(y) & ~pd.isna(labels)
    x, y, labels = x[valid], y[valid], labels[valid]
    if not len(x):
        raise ValueError('no complete observations to plot')
    names = pd.unique(labels)
    if (options['connect_centers'] or options['show_midpoint']) and len(names) != 2:
        raise ValueError('connecting centers and their midpoint require exactly two groups')
    colors = sample_colors(names, options['colors'])
    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    bounds = [(x.min(), x.max()), (y.min(), y.max())]
    intervals = options['show_confidence'] or options['show_prediction']
    for name, color in zip(names, colors):
        xx, yy = x[labels == name], y[labels == name]
        visible = np.column_stack([xx, yy])
        if options['deduplicate']:
            visible = np.unique(visible, axis=0)
        marker = options['markers'].get(name, 'o') if isinstance(options['markers'], Mapping) else options['markers']
        label = options['group_labels'].get(name, str(name)) if options['group_labels'] else str(name)
        ax.scatter(*visible.T, s=options['point_size'], color=color, alpha=options['alpha'],
                   marker=marker, edgecolors=options['edge_color'], linewidths=options['edge_width'],
                   label=label, zorder=3)
        if not (options['show_regression'] or intervals):
            continue
        fitted = _regression(xx, yy, confidence, intervals)
        if fitted is None:
            warnings.warn(f'{name}: regression omitted; need at least two distinct x values',
                          UserWarning, stacklevel=2)
            continue
        grid, mean, ci, pi = fitted
        line_color = color if options['regression_color'] is None else options['regression_color']
        if options['show_regression']:
            bounds[1] = (min(bounds[1][0], mean.min()), max(bounds[1][1], mean.max()))
            ax.plot(grid, mean, color=line_color, lw=options['regression_width'],
                    linestyle=options['regression_style'], label=f'{name}: OLS', zorder=4)
        if intervals and ci is None:
            warnings.warn(f'{name}: intervals omitted; need at least three observations',
                          UserWarning, stacklevel=2)
        for layer, half, label in [('prediction', pi, 'Прогнозный интервал'),
                                    ('confidence', ci, 'ДИ среднего')]:
            if not options[f'show_{layer}'] or half is None:
                continue
            band_color = line_color if options[f'{layer}_color'] is None else options[f'{layer}_color']
            ax.fill_between(grid, mean - half, mean + half, color=band_color,
                            alpha=options[f'{layer}_alpha'], linewidth=options[f'{layer}_width'],
                            linestyle=options[f'{layer}_style'],
                            label=f'{name}: {label} {confidence:.0%}', zorder=1)
            bounds[1] = (min(bounds[1][0], (mean - half).min()),
                         max(bounds[1][1], (mean + half).max()))
    lines = {} if lines is None else lines
    for (name, values), color in zip(lines.items(), sample_colors(lines, options['line_colors'])):
        xx, yy = np.asarray(values, dtype=float)
        if xx.ndim != 1 or not len(xx) or xx.shape != yy.shape or not np.isfinite([xx, yy]).all():
            raise ValueError('each line must contain two matching finite 1D arrays')
        line_style = (options['line_styles'] or {}).get(name, '-')
        ax.plot(xx, yy, color=color, lw=options['line_width'], ls=line_style, label=name, zorder=4)
        for dim, values in enumerate([xx, yy]):
            bounds[dim] = (min(bounds[dim][0], values.min()), max(bounds[dim][1], values.max()))
    for name, point in ({} if highlights is None else highlights).items():
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all():
            raise ValueError('each highlight must contain two finite coordinates')
        ax.plot(*point, color=options['highlight_color'], marker=options['highlight_marker'],
                markersize=options['highlight_size'], linestyle='',
                markeredgecolor=options['highlight_edge_color'],
                markeredgewidth=options['highlight_edge_width'], label=name, zorder=9)
        if options['highlight_annotate']:
            ax.annotate(name, point, xytext=(7, 8), textcoords='offset points',
                        fontsize=options['highlight_label_size'], fontfamily=options['font_family'],
                        zorder=10)
        for dim, value in enumerate(point):
            bounds[dim] = (min(bounds[dim][0], value), max(bounds[dim][1], value))
    if any(options[key] for key in ['show_centers', 'connect_centers', 'show_midpoint',
                                    'show_total_center']):
        centers = np.array([[x[labels == name].mean(), y[labels == name].mean()] for name in names])
        if options['connect_centers']:
            ax.plot(*centers.T, color=options['connection_color'], lw=options['connection_width'],
                    solid_capstyle='round', label='Отрезок центров', zorder=6)
        if options['show_centers']:
            for i, (center, color) in enumerate(zip(centers, colors)):
                ax.plot(*center, marker=options['center_marker'], color=color, linestyle='',
                        markersize=options['center_size'], markeredgecolor='black',
                        markeredgewidth=.7, label='Центры классов' if i == 0 else None, zorder=7)
        if options['show_midpoint']:
            ax.plot(*centers.mean(axis=0), marker='D', color=options['midpoint_color'],
                    markersize=options['midpoint_size'], markeredgecolor='black',
                    linestyle='', label='Середина отрезка', zorder=8)
        if options['show_total_center']:
            ax.plot(x.mean(), y.mean(), marker='*', color=options['total_center_color'],
                    markersize=options['total_center_size'], markeredgecolor='black',
                    markeredgewidth=.5, linestyle='', label='Общий центр', zorder=9)
    if options['level'] is not None:
        level_line = ax.axhline if options['level_axis'] == 'y' else ax.axvline
        level_line(options['level'], color=options['level_color'], alpha=options['level_alpha'],
                   linewidth=options['level_width'], linestyle=options['level_style'],
                   label=options['level_label'], zorder=2)
        dim = 1 if options['level_axis'] == 'y' else 0
        bounds[dim] = (min(bounds[dim][0], options['level']), max(bounds[dim][1], options['level']))
    _sync_limits(ax, bounds, options)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_box_aspect(1)
    for axis in (ax.xaxis, ax.yaxis):
        if options['major_step'] is not None:
            axis.set_major_locator(MultipleLocator(options['major_step']))
        axis.set_minor_locator(AutoMinorLocator(options['minor_divisions']))
    style_axes(ax, options)
    draw_legend(ax, options)
    return fig, ax
