"""Квадратные PR-графики с Average Precision и поточечными интервалами."""

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from numpy.random import SeedSequence

from ._curves import bootstrap_curves, prepare_scores, pr_values
from ._style import BASE_STYLE, merge_style, sample_colors, style_axes


PR_STYLE = {
    **BASE_STYLE, 'figsize': (6, 6), 'colors': None,
    'line_width': 2.5, 'line_style': '-',
    'show_bootstrap': True, 'bootstrap_every': 10,
    'bootstrap_width': .7, 'bootstrap_alpha': .08,
    'show_band': True, 'band_alpha': .18,
    'baseline_color': '#777777', 'baseline_width': 1.2, 'baseline_style': '--',
    'axis_color': '#333333', 'axis_width': 1.1,
    'major_step': .2, 'minor_divisions': 2, 'grid': True, 'grid_alpha': .2,
    'label_size': 11, 'tick_size': 9, 'title': 'PR-кривые',
    'legend': True, 'legend_size': 9, 'legend_location': 'lower left',
}


def pr_plot(y_true, scores, *, n_bootstrap=500, confidence=.95, seed=0,
            style=None, ax=None, bootstrap=None):
    """Построить ступенчатую PR с AP и поточечными интервалами; вернуть (fig, ax).

    Большие оценки соответствуют классу 1. Стратифицированный бутстрэп
    не переобучает модели. Готовые расчеты bootstrap_curves можно передать
    через bootstrap; они имеют приоритет над n_bootstrap.
    """
    options = merge_style(PR_STYLE, style)
    y, models = prepare_scores(y_true, scores)
    if n_bootstrap < 0 or not 0 < confidence < 1 or options['bootstrap_every'] < 1:
        raise ValueError('invalid bootstrap count, confidence or bootstrap_every')
    if bootstrap is None and n_bootstrap:
        seed = SeedSequence(seed)
        bootstrap = {name: bootstrap_curves(y, score, n_bootstrap=n_bootstrap,
                                           confidence=confidence, seed=seed, curves=('pr',),
                                           bootstrap_every=options['bootstrap_every'])
                     for name, score in models.items()}
    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    for (name, score), color in zip(models.items(), sample_colors(models, options['colors'])):
        recall, precision, ap = pr_values(y, score)
        label = f'{name}: AP = {ap:.3f}'
        if bootstrap is not None:
            grid, summary = bootstrap[name]['grid'], bootstrap[name]['pr']
            low, high = summary['ci']
            label += f' [{low:.3f}; {high:.3f}]'
            if options['show_band']:
                ax.fill_between(grid, *summary['band'], step='pre',
                                color=color, alpha=options['band_alpha'], zorder=0)
            if options['show_bootstrap']:
                ax.step(grid, summary['lines'].T, where='pre', color=color,
                        alpha=options['bootstrap_alpha'], lw=options['bootstrap_width'], zorder=1)
        ax.step(recall, precision, where='pre', color=color,
                lw=options['line_width'], linestyle=options['line_style'], label=label, zorder=3)
    ax.axhline(y.mean(), color=options['baseline_color'], lw=options['baseline_width'],
               linestyle=options['baseline_style'], label=f'Baseline: {y.mean():.3f}', zorder=2)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel='Recall', ylabel='Precision')
    ax.set_box_aspect(1)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(options['major_step']))
        axis.set_minor_locator(AutoMinorLocator(options['minor_divisions']))
    style_axes(ax, options)
    if options['legend']:
        ax.legend(loc=options['legend_location'], frameon=False,
                  prop={'family': options['font_family'], 'size': options['legend_size']})
    return fig, ax
