"""Тепловые карты корреляций с числовыми подписями."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ._style import BASE_STYLE, merge_style, style_axes


CORRELATION_STYLE = {
    **BASE_STYLE, 'figsize': (6, 6), 'cmap': 'coolwarm',
    'annotate': True, 'annotation_size': 8, 'value_format': '.2f',
    'label_rotation': 90, 'colorbar': True, 'colorbar_label': 'Корреляция',
}


def correlation_plot(data, *, features=None, method='pearson', style=None, ax=None):
    """Рассчитать корреляции и показать heatmap; вернуть (fig, ax)."""
    options = merge_style(CORRELATION_STYLE, style)
    data = pd.DataFrame(data)
    data = data if features is None else data[features]
    corr = data.corr(method=method)
    if corr.empty:
        raise ValueError('provide at least one numeric feature')
    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    image = ax.imshow(corr, vmin=-1, vmax=1, cmap=options['cmap'])
    positions = np.arange(len(corr))
    ax.set(xticks=positions, yticks=positions,
           xticklabels=corr.columns, yticklabels=corr.index)
    ax.tick_params(axis='x', labelrotation=options['label_rotation'])
    if options['annotate']:
        for i, j in np.ndindex(corr.shape):
            ax.text(j, i, format(corr.iloc[i, j], options['value_format']),
                    ha='center', va='center', fontsize=options['annotation_size'],
                    fontfamily=options['font_family'])
    style_axes(ax, options, grid_axis=None)
    if options['colorbar']:
        bar = fig.colorbar(image, ax=ax, shrink=.8, label=options['colorbar_label'])
        bar.ax.tick_params(labelsize=options['tick_size'])
        bar.ax.yaxis.label.set_size(options['label_size'])
        bar.ax.yaxis.label.set_fontfamily(options['font_family'])
        for label in bar.ax.get_yticklabels():
            label.set_fontfamily(options['font_family'])
    return fig, ax
