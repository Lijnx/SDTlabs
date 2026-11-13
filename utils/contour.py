"""Контуры скалярной функции и срезы многомерных моделей."""

import matplotlib.pyplot as plt
import numpy as np

from ._style import BASE_STYLE, draw_legend, merge_style, style_axes


CONTOUR_STYLE = {
    **BASE_STYLE, 'figsize': (6, 6), 'fill': True, 'fill_mode': 'regions',
    'colors': ['#3671a8', '#d97362'], 'cmap': 'coolwarm', 'fill_alpha': .16,
    'fill_levels': 21, 'vmin': None, 'vmax': None,
    'contour_color': '#777777', 'contour_width': .6, 'contour_style': '--',
    'label_levels': True, 'level_format': '%g', 'level_size': 8,
    'show_boundary': True, 'boundary_color': 'black', 'boundary_width': 1.5,
    'boundary_style': '-', 'boundary_label': 'Граница',
    'show_missing_boundary': False, 'missing_boundary_text': 'Граница вне окна',
    'xlabel': None, 'ylabel': None, 'grid': True,
    'legend': True, 'legend_location': 'best', 'legend_size': 9,
}


def contour_plot(response, *, xlim=None, ylim=None, features=(0, 1), fixed=None,
                 threshold=0, levels=None, resolution=160, style=None, ax=None):
    """Показать функцию response(X) или готовые (xx, yy, z); вернуть (fig, ax).

    fixed задает полный вектор фиксированных координат, features - две меняющиеся.
    Без fixed функция получает двумерные строки. Модели здесь не обучаются.
    """
    options = merge_style(CONTOUR_STYLE, style)
    if options['fill_mode'] not in ['regions', 'continuous']:
        raise ValueError('fill_mode must be regions or continuous')
    if resolution < 2 or not np.isfinite(threshold):
        raise ValueError('resolution must be at least 2 and threshold must be finite')
    if ax is None:
        fig, ax = plt.subplots(figsize=options['figsize'], layout='constrained')
    else:
        fig = ax.figure
    if callable(response):
        if (xlim is None or ylim is None) and not ax.has_data():
            raise ValueError('provide xlim and ylim when no observations have been plotted')
        xlim = ax.get_xlim() if xlim is None else xlim
        ylim = ax.get_ylim() if ylim is None else ylim
        bounds = np.asarray([xlim, ylim], dtype=float)
        if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(np.diff(bounds) <= 0):
            raise ValueError('limits must be finite increasing pairs')
        xx, yy = np.meshgrid(np.linspace(*xlim, resolution), np.linspace(*ylim, resolution))
        fixed = np.zeros(2) if fixed is None else np.asarray(fixed, dtype=float)
        if (fixed.ndim != 1 or not np.isfinite(fixed).all() or len(features) != 2
                or features[0] == features[1]
                or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(fixed) for i in features)):
            raise ValueError('features must select two distinct coordinates of the finite fixed vector')
        mesh = np.tile(fixed, (xx.size, 1))
        mesh[:, features[0]], mesh[:, features[1]] = xx.ravel(), yy.ravel()
        z = np.asarray(response(mesh), dtype=float)
        if z.shape != (xx.size,):
            raise ValueError('response must return one scalar per grid row')
        z = z.reshape(xx.shape)
    else:
        xx, yy, z = (np.asarray(values, dtype=float) for values in response)
        if xx.ndim != 2 or xx.shape != yy.shape or xx.shape != z.shape or min(xx.shape) < 2:
            raise ValueError('ready grids must contain three matching 2D arrays')
        xlim = (xx.min(), xx.max()) if xlim is None else xlim
        ylim = (yy.min(), yy.max()) if ylim is None else ylim
    if not all(np.isfinite(values).all() for values in [xx, yy, z]):
        raise ValueError('grid coordinates and responses must be finite')
    if options['fill']:
        if options['fill_mode'] == 'regions':
            ax.contourf(xx, yy, z >= threshold, levels=[-.5, .5, 1.5],
                        colors=options['colors'], alpha=options['fill_alpha'], zorder=0)
        else:
            low = z.min() if options['vmin'] is None else options['vmin']
            high = z.max() if options['vmax'] is None else options['vmax']
            if low == high:
                low, high = low - .5, high + .5
            ax.contourf(xx, yy, z, levels=np.linspace(low, high, options['fill_levels']),
                        cmap=options['cmap'], vmin=low, vmax=high,
                        alpha=options['fill_alpha'], zorder=0)
    selected = [] if levels is None else sorted(set(levels))
    selected = [value for value in selected if z.min() < value < z.max()
                and not (options['show_boundary'] and value == threshold)]
    if selected:
        contours = ax.contour(xx, yy, z, levels=selected, colors=options['contour_color'],
                              linewidths=options['contour_width'],
                              linestyles=options['contour_style'], zorder=2)
        if options['label_levels']:
            labels = ax.clabel(contours, fmt=options['level_format'], fontsize=options['level_size'])
            for label in labels:
                label.set_fontfamily(options['font_family'])
    if options['show_boundary']:
        if z.min() < threshold < z.max():
            boundary = ax.contour(xx, yy, z, levels=[threshold])
            for i, segment in enumerate(boundary.allsegs[0]):
                ax.plot(*segment.T, color=options['boundary_color'], lw=options['boundary_width'],
                        ls=options['boundary_style'],
                        label=options['boundary_label'] if i == 0 else None, zorder=4)
            boundary.remove()
        elif options['show_missing_boundary']:
            ax.text(.03, .97, options['missing_boundary_text'], transform=ax.transAxes,
                    va='top', fontsize=options['level_size'], fontfamily=options['font_family'])
    ax.set(xlim=xlim, ylim=ylim)
    if options['xlabel'] is not None:
        ax.set_xlabel(options['xlabel'])
    if options['ylabel'] is not None:
        ax.set_ylabel(options['ylabel'])
    ax.set_box_aspect(1)
    style_axes(ax, options)
    draw_legend(ax, options)
    return fig, ax
