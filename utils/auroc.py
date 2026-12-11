"""Квадратные ROC-графики со стратифицированным бутстрэпом."""

from collections.abc import Mapping

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from numpy.random import SeedSequence

from ._curves import bootstrap_curves, point_values, prepare_scores, roc_values
from ._style import BASE_STYLE, draw_legend, merge_style, sample_colors, style_axes


AUROC_STYLE = {
    **BASE_STYLE, 'colors': None, 'line_width': 2.5, 'line_style': '-',
    'show_bootstrap': True, 'bootstrap_every': 10,
    'bootstrap_width': .7, 'bootstrap_alpha': .08,
    'show_band': True, 'band_alpha': .18,
    'baseline_color': '#777777', 'baseline_width': 1.2, 'baseline_style': '--',
    'axis_color': '#333333', 'axis_width': 1.1,
    'major_step': .2, 'minor_divisions': 2, 'grid': True, 'grid_alpha': .2,
    'label_size': 11, 'tick_size': 9,
    'legend_size': 9, 'legend': True, 'legend_location': 'lower right',
    'titles': True, 'title': 'ROC-кривые', 'figsize': (6, 6),
    'show_point': True, 'point_color': 'black', 'point_marker': 'o', 'point_size': 6,
    'point_label': None, 'show_point_ci': True, 'point_ci_width': 1.5,
}


def auroc_plot(y_true, scores, *, n_bootstrap=500, confidence=.95, seed=0,
               style=None, ax=None, bootstrap=None, threshold=None):
    """Построить ROC с AUROC и поточечными интервалами; вернуть (fig, ax).

    Большие оценки соответствуют классу 1. Стратифицированный бутстрэп
    не переобучает модели. Готовые расчеты bootstrap_curves можно передать
    через bootstrap; они имеют приоритет над n_bootstrap.
    threshold задает порог в единицах scores, число или словарь по моделям.
    Рабочая точка и ее CI могут быть переданы в готовом bootstrap[name]['point'].
    point_color и point_marker принимают также словари по моделям.
    """
    options = merge_style(AUROC_STYLE, style)
    y, models = prepare_scores(y_true, scores)
    if n_bootstrap < 0 or not 0 < confidence < 1 or options['bootstrap_every'] < 1:
        raise ValueError('invalid bootstrap count, confidence or bootstrap_every')
    thresholds = {name: threshold.get(name) if isinstance(threshold, Mapping) else threshold for name in models}
    if any(value is not None and not np.isfinite(value) for value in thresholds.values()):
        raise ValueError('thresholds must be finite')
    if bootstrap is None and n_bootstrap:
        seed = SeedSequence(seed)
        bootstrap = {name: bootstrap_curves(y, score, n_bootstrap=n_bootstrap,
                                           confidence=confidence, seed=seed, curves=('roc',),
                                           bootstrap_every=options['bootstrap_every'], threshold=thresholds[name])
                     for name, score in models.items()}
    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    for (name, score), color in zip(models.items(), sample_colors(models, options['colors'])):
        fpr, tpr, area = roc_values(y, score)
        label = f'{name}: AUROC = {area:.3f}'
        if bootstrap is not None:
            grid, summary = bootstrap[name]['grid'], bootstrap[name]['roc']
            low, high = summary['ci']
            label += f' [{low:.3f}; {high:.3f}]'
            if options['show_band']:
                ax.fill_between(grid, *summary['band'], color=color,
                                alpha=options['band_alpha'], linewidth=0, zorder=0)
            if options['show_bootstrap']:
                ax.plot(grid, summary['lines'].T, color=color,
                        lw=options['bootstrap_width'], alpha=options['bootstrap_alpha'], zorder=1)
        ax.plot(fpr, tpr, color=color, lw=options['line_width'],
                linestyle=options['line_style'], label=label, zorder=3)
        point = None if bootstrap is None else bootstrap[name].get('point')
        cutoff = thresholds[name]
        if point is not None and cutoff is not None and cutoff != point['threshold']:
            raise ValueError('threshold does not match the precomputed operating point')
        if options['show_point'] and (cutoff is not None or point is not None):
            cutoff = point['threshold'] if cutoff is None else cutoff
            value = point_values(y, score, cutoff) if point is None else point['value']
            fpr_point, sensitivity = value
            label = options['point_label'] or f'Порог score = {cutoff:g}'
            label = f'{name}: {label}\nSe = {sensitivity:.3f}; Sp = {1 - fpr_point:.3f}'
            point_color = options['point_color']
            point_marker = options['point_marker']
            if isinstance(point_color, Mapping):
                point_color = point_color.get(name, color)
            if isinstance(point_marker, Mapping):
                point_marker = point_marker.get(name, AUROC_STYLE['point_marker'])
            if point is not None and options['show_point_ci']:
                low, high = point['ci']
                ax.hlines(sensitivity, low[0], high[0], color=point_color,
                          lw=options['point_ci_width'], zorder=5)
                ax.vlines(fpr_point, low[1], high[1], color=point_color,
                          lw=options['point_ci_width'], zorder=5)
                label += (f"\nCI{100 * point['confidence']:g}: Se [{low[1]:.3f}; {high[1]:.3f}]"
                          f'\nSp [{1 - high[0]:.3f}; {1 - low[0]:.3f}]')
            ax.plot(*value, marker=point_marker, color=point_color,
                    markersize=options['point_size'], linestyle='', label=label, zorder=6)
    ax.plot([0, 1], [0, 1], color=options['baseline_color'],
            lw=options['baseline_width'], linestyle=options['baseline_style'],
            label='Baseline: AUROC = 0.5', zorder=2)

    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='False Positive Rate (FPR)',
           ylabel='True Positive Rate (TPR)')
    ax.set_box_aspect(1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(options['major_step']))
        axis.set_minor_locator(AutoMinorLocator(options['minor_divisions']))
    style_axes(ax, options)
    draw_legend(ax, options)
    return fig, ax
