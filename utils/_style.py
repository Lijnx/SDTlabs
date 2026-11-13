"""Shared defaults and small styling helpers for the plotting functions."""

from collections.abc import Mapping
from numbers import Real
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import is_color_like, to_rgba
from matplotlib import font_manager


# Register project fonts for this process without changing the system.
for path in sorted(Path(__file__).with_name('fonts').glob('*.ttf')):
    font_manager.fontManager.addfont(str(path))
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans']


BASE_STYLE = {
    'figsize': None, 'font_family': 'Arial',
    'label_size': 10, 'tick_size': 10, 'title_size': 12,
    'axis_color': '#333333', 'axis_width': .8,
    'grid': False, 'grid_alpha': .2, 'titles': True, 'title': None,
}


def auto(value, calculated):
    """Use a calculated default only when the override is None."""
    return calculated if value is None else value


def merge_style(defaults, overrides):
    """Merge a partial style without mutating either input; catch misspelled keys."""
    if overrides is not None and not isinstance(overrides, Mapping):
        raise TypeError('style must be a mapping or None')
    options = defaults | dict(overrides or {})
    unknown = options.keys() - defaults.keys()
    if unknown:
        raise ValueError(f'unknown style keys: {sorted(unknown)}')
    if 'orientation' in options and options['orientation'] not in {'horizontal', 'vertical'}:
        raise ValueError('orientation must be horizontal or vertical')
    for key, value in options.items():
        if value is None:
            continue
        if key.endswith('_alpha') and not (isinstance(value, Real) and 0 <= value <= 1):
            raise ValueError(f'{key} must be between 0 and 1')
        if key.endswith(('_size', '_width')):
            valid = isinstance(value, Real) and value < float('inf') and (
                value >= 0 if key.endswith('_width') else value > 0)
            if not valid:
                raise ValueError(f'{key} must be finite and non-negative (sizes positive), or None')
    return options


def sample_colors(names, colors=None):
    """Resolve a shared color, a cyclic palette or a partial name-to-color mapping."""
    palette = plt.rcParams['axes.prop_cycle'].by_key()['color']
    if colors is not None and not isinstance(colors, Mapping):
        palette = [colors] if is_color_like(colors) else list(colors)
        if not palette:
            raise ValueError('colors cannot be empty')
    return [to_rgba(colors.get(name, palette[i % len(palette)])
                    if isinstance(colors, Mapping) else palette[i % len(palette)])
            for i, name in enumerate(names)]


def style_axes(ax, options, *, grid_axis='both', title=True):
    """Apply typography and axis appearance, preserving locators and hidden spines."""
    for spine in ax.spines.values():
        spine.set(color=options['axis_color'], linewidth=options['axis_width'])
    for axis in (ax.xaxis, ax.yaxis):
        axis.label.set(fontsize=auto(options['label_size'], 10),
                       family=options['font_family'])
    ax.tick_params(colors=options['axis_color'], labelsize=auto(options['tick_size'], 10))
    for tick in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        tick.set_fontfamily(options['font_family'])
    ax.set_axisbelow(True)
    ax.grid(False)
    if grid_axis is not None and options['grid']:
        ax.grid(True, axis=grid_axis, alpha=options['grid_alpha'])
    if title and (options['title'] is not None or not options['titles']):
        ax.set_title(options['title'] if options['titles'] else '',
                     fontsize=options['title_size'], fontfamily=options['font_family'])


def draw_legend(ax, options):
    """Обновить легенду всех слоев, исключив повторяющиеся подписи."""
    if options['legend']:
        handles, labels = ax.get_legend_handles_labels()
        entries = dict(zip(labels, handles))
        selected = options.get('legend_labels')
        if selected is not None:
            entries = {label: entries[label] for label in selected if label in entries}
        if entries:
            ax.legend(entries.values(), entries.keys(), loc=options['legend_location'],
                      frameon=False, ncol=options.get('legend_columns', 1),
                      prop={'family': options['font_family'], 'size': options['legend_size']})
        elif ax.get_legend() is not None:
            ax.get_legend().remove()
