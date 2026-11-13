"""Матрицы пар признаков с плотностями на диагонали."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from ._style import merge_style, sample_colors, style_axes
from .raincloud import _density
from .scatter import SCATTER_STYLE, scatter_plot


PAIR_STYLE = {
    **SCATTER_STYLE, 'figsize': None, 'legend_location': 'center',
    'legend_columns': 3, 'density_alpha': .15, 'density_width': 1.5,
}


def pair_plot(data, *, features=None, rows=None, columns=None, groups=None,
              resolution=200, style=None, subfig=None):
    """Показать все пары или прямоугольный блок; вернуть (fig, axes).

    Легенда общая; подписи и шкалы остаются у каждой панели.
    """
    options = merge_style(PAIR_STYLE, style)
    data = pd.DataFrame(data)
    features = list(data.columns if features is None else features)
    rows = features if rows is None else list(rows)
    columns = features if columns is None else list(columns)
    if not rows or not columns or resolution < 2:
        raise ValueError('provide nonempty feature lists and resolution of at least 2')
    labels = np.repeat('Данные', len(data)) if groups is None else np.asarray(groups)
    if labels.shape != (len(data),):
        raise ValueError('groups must contain one label per observation')
    names = pd.unique(labels[~pd.isna(labels)])
    colors = sample_colors(names, options['colors'])
    if subfig is None:
        size = options['figsize'] or (2.2 * len(columns), 2.2 * len(rows) + .6)
        fig = plt.figure(figsize=size, layout='constrained')
    else:
        fig = subfig
    if options['legend']:
        header, body = fig.subfigures(2, 1, height_ratios=[.6, 2.2 * len(rows)])
    else:
        body = fig
    axes = body.subplots(len(rows), len(columns), squeeze=False)
    point_style = {key: value for key, value in options.items() if key in SCATTER_STYLE}
    point_style |= {'legend': False, 'share_limits': False, 'title': None}
    point_style['colors'] = dict(zip(names, colors))
    for row, y in enumerate(rows):
        for col, x in enumerate(columns):
            ax = axes[row, col]
            if x != y:
                scatter_plot(data[x], data[y], groups=labels, style=point_style, ax=ax)
                continue
            values = data[x].to_numpy(dtype=float)
            finite = values[np.isfinite(values) & ~pd.isna(labels)]
            if not len(finite):
                raise ValueError(f'{x}: no finite observations')
            grid = np.linspace(finite.min() - .5, finite.max() + .5, resolution)
            for name, color in zip(names, colors):
                sample = values[(labels == name) & np.isfinite(values)]
                if not len(sample):
                    continue
                density = (_density(sample, grid) if len(sample) < 2 or np.ptp(sample) == 0
                           else gaussian_kde(sample)(grid))
                ax.plot(grid, density, color=color, lw=options['density_width'])
                ax.fill_between(grid, density, color=color, alpha=options['density_alpha'])
            ax.set(xlabel=x, ylabel='Плотность')
            ax.set_box_aspect(1)
            style_axes(ax, options | {'title': None})
    if options['legend']:
        handles = []
        for name, color in zip(names, colors):
            marker = options['markers'].get(name, 'o') if isinstance(options['markers'], Mapping) else options['markers']
            label = options['group_labels'].get(name, str(name)) if options['group_labels'] else str(name)
            handles.append(plt.Line2D([], [], color=color, marker=marker, linestyle='', label=label))
        if options['legend_labels'] is not None:
            entries = {handle.get_label(): handle for handle in handles}
            handles = [entries[label] for label in options['legend_labels'] if label in entries]
        if handles:
            header.legend(handles=handles, loc=options['legend_location'], frameon=False,
                          ncol=options['legend_columns'],
                          prop={'family': options['font_family'], 'size': options['legend_size']})
    if options['titles'] and options['title']:
        fig.suptitle(options['title'], fontsize=options['title_size'], fontfamily=options['font_family'])
    return fig, axes
