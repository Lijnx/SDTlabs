"""Square ROC plots with stratified bootstrap curves and pointwise intervals."""

from collections.abc import Mapping
from numbers import Integral

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import is_color_like, to_rgba
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
from sklearn.metrics import auc, roc_curve


AUROC_STYLE = {
    'colors': None, 'line_width': 2.5, 'line_style': '-',
    'show_bootstrap': True, 'bootstrap_every': 10,
    'bootstrap_width': .7, 'bootstrap_alpha': .08,
    'show_band': True, 'band_alpha': .18,
    'baseline_color': '#777777', 'baseline_width': 1.2, 'baseline_style': '--',
    'axis_color': '#333333', 'axis_width': 1.1,
    'major_step': .2, 'minor_divisions': 2, 'grid': True, 'grid_alpha': .2,
    'font_family': 'DejaVu Sans', 'label_size': 11, 'tick_size': 9,
    'title_size': 12, 'legend_size': 9, 'legend': True,
    'titles': True, 'title': 'ROC-кривые', 'figsize': (6, 6),
}


def auroc_plot(y_true, scores, *, n_bootstrap=500, confidence=.95, seed=0,
               style=None, ax=None):
    """Plot binary ROC curves; return ``(figure, axes)``.

    ``y_true`` contains both 0 and 1; larger scores indicate class 1.
    ``scores`` is a 1D array or a name-to-array mapping, in the same row order.
    ``style`` overrides selected keys of ``AUROC_STYLE``. An existing ``ax``
    can belong to a Figure or SubFigure; its plotting area is always square.

    Bootstrap resamples observations within each class, using the same indices
    for all models. The percentile band is pointwise on a shared FPR grid,
    conditional on the fitted models. No models are retrained. Display thinning
    never changes the band; ``n_bootstrap=0`` disables both bootstrap layers.
    """
    options = AUROC_STYLE | (style or {})
    unknown = set(options) - AUROC_STYLE.keys()
    if unknown:
        raise ValueError(f"unknown style keys: {sorted(unknown)}")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, Integral) or n_bootstrap < 0:
        raise ValueError('n_bootstrap must be a non-negative integer')
    if not 0 < confidence < 1:
        raise ValueError('confidence must be between 0 and 1')
    every = options['bootstrap_every']
    if isinstance(every, bool) or not isinstance(every, Integral) or every < 1:
        raise ValueError('bootstrap_every must be a positive integer')
    if options['major_step'] <= 0 or options['minor_divisions'] < 1:
        raise ValueError('major_step must be positive and minor_divisions must be at least 1')

    y = np.asarray(y_true)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('y_true must be a 1D array containing both classes 0 and 1')
    models = scores if isinstance(scores, Mapping) else {'Модель': scores}
    if not models:
        raise ValueError('scores must contain at least one model')
    palette = plt.rcParams['axes.prop_cycle'].by_key()['color']
    colors = options['colors']
    if colors is not None and not isinstance(colors, Mapping):
        palette = [colors] if is_color_like(colors) else list(colors)
        if not palette:
            raise ValueError('colors cannot be empty')
    prepared = []
    for i, (name, values) in enumerate(models.items()):
        values = np.asarray(values, dtype=float)
        if values.shape != y.shape or not np.isfinite(values).all():
            raise ValueError(f'scores for {name!r} must be finite and have the same 1D shape as y_true')
        color = palette[i % len(palette)]
        if isinstance(colors, Mapping):
            color = colors.get(name, color)
        prepared.append((str(name), values, to_rgba(color)))

    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    grid = np.linspace(0, 1, 501)
    show_band, show_bootstrap = options['show_band'], options['show_bootstrap']
    repeats = n_bootstrap if show_band or show_bootstrap else 0
    curves = np.empty((len(prepared), repeats, len(grid))) if show_band and repeats else None
    groups = [np.flatnonzero(y == cls) for cls in [0, 1]]
    rng = np.random.default_rng(seed)
    for b in range(repeats):
        indices = np.concatenate([rng.choice(group, size=len(group), replace=True)
                                  for group in groups])
        for i, (_, values, color) in enumerate(prepared):
            fpr, tpr, _ = roc_curve(y[indices], values[indices])
            if curves is not None:
                curves[i, b] = np.interp(grid, fpr, tpr)
            if show_bootstrap and b % every == 0:
                ax.plot(fpr, tpr, color=color, lw=options['bootstrap_width'],
                        alpha=options['bootstrap_alpha'], zorder=1)

    for i, (name, values, color) in enumerate(prepared):
        if curves is not None:
            tail = (1 - confidence) / 2
            lower, upper = np.quantile(curves[i], [tail, 1 - tail], axis=0)
            ax.fill_between(grid, lower, upper, color=color,
                            alpha=options['band_alpha'], linewidth=0, zorder=0)
        fpr, tpr, _ = roc_curve(y, values)
        ax.plot(fpr, tpr, color=color, lw=options['line_width'],
                linestyle=options['line_style'], zorder=3,
                label=f'{name}: AUROC = {auc(fpr, tpr):.3f}')
    ax.plot([0, 1], [0, 1], color=options['baseline_color'],
            lw=options['baseline_width'], linestyle=options['baseline_style'],
            label='Baseline: AUROC = 0.5', zorder=2)

    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='False Positive Rate (FPR)',
           ylabel='True Positive Rate (TPR)')
    ax.set_box_aspect(1)
    for spine in ax.spines.values():
        spine.set(color=options['axis_color'], linewidth=options['axis_width'])
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(options['major_step']))
        axis.set_minor_locator(AutoMinorLocator(options['minor_divisions']))
        axis.label.set(fontsize=options['label_size'], family=options['font_family'])
    ax.tick_params(colors=options['axis_color'], labelsize=options['tick_size'])
    for tick in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        tick.set_fontfamily(options['font_family'])
    ax.set_axisbelow(True)
    ax.grid(options['grid'], alpha=options['grid_alpha'])
    if options['titles']:
        ax.set_title(options['title'], fontsize=options['title_size'],
                     fontfamily=options['font_family'])
    if options['legend']:
        ax.legend(loc='lower right', frameon=False,
                  prop={'family': options['font_family'], 'size': options['legend_size']})
    return fig, ax
