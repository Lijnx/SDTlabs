"""Check that explicit style sizes survive all automatic sizing modes."""

import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from sklearn.metrics import roc_curve

from utils import RAINCLOUD_STYLE, UPSET_STYLE, auroc_plot, raincloud_plot, upset_plot


class PlotStyleTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({'A': [1, 1, 0, 0, 1],
                                  'B': [1, 0, 1, 0, 1], 'C': [0, 1, 1, 0, 1]})
        self.values = np.random.default_rng(0).normal(size=500)

    def tearDown(self):
        plt.close('all')

    def test_upset_explicit_sizes_survive_sizing_passes(self):
        for orientation in ['horizontal', 'vertical']:
            for size in [None, (7, 5)]:
                with self.subTest(orientation=orientation, figsize=size):
                    fig, (bars, matrix, sets) = upset_plot(self.data, style={
                        'orientation': orientation, 'figsize': size, 'dot_size': 49,
                        'label_size': 13, 'tick_size': 7, 'count_size': 11,
                        'connection_width': 2, 'bar_width': .45,
                    })
                    fig.canvas.draw()
                    for dots in matrix.collections:
                        np.testing.assert_array_equal(dots.get_sizes(), [49])
                    self.assertTrue(all(line.get_linewidth() == 2 for line in matrix.lines))
                    self.assertEqual(bars.xaxis.label.get_fontsize(), 13)
                    self.assertTrue(all(label.get_fontsize() == 11 for label in bars.texts))
                    for rect in bars.patches:
                        self.assertAlmostEqual(rect.get_height() if orientation == 'vertical'
                                               else rect.get_width(), .45)
                    plt.close(fig)

    def test_upset_automatic_sizes_follow_available_space(self):
        sizes=[]
        for figsize in [(4, 3), (12, 9)]:
            fig, (_, matrix, _) = upset_plot(self.data, style={'figsize': figsize})
            sizes.append(matrix.collections[0].get_sizes()[0])
            plt.close(fig)
        self.assertLess(*sizes)

    def test_subfigure_parent_size_takes_priority(self):
        fig=plt.figure(figsize=(12, 5), layout='constrained')
        left, right = fig.subfigures(1, 2)
        upset_plot(self.data, style={'figsize': (30, 30), 'element_size': 90,
                                     'dot_size': 36}, subfig=left)
        _, ax=raincloud_plot(self.values, style={'figsize': (30, 30),
                                                 'scatter_size': 49}, subfig=right)
        fig.canvas.draw()
        np.testing.assert_array_equal(fig.get_size_inches(), [12, 5])
        np.testing.assert_array_equal(ax.collections[1].get_sizes(), [49])

    def test_raincloud_explicit_and_automatic_marker_sizes(self):
        automatic=[]
        for figsize in [(3, 2), (10, 7)]:
            for fixed in [None, 64]:
                fig, ax=raincloud_plot({name: self.values[:50] for name in ['A', 'B', 'C']}, style={
                    'figsize': figsize, 'scatter_size': fixed, 'scatter_alpha': .3})
                dots=ax.collections[1]
                self.assertEqual(dots.get_alpha(), .3)
                if fixed is None:
                    automatic.append(dots.get_sizes()[0])
                else:
                    np.testing.assert_array_equal(dots.get_sizes(), [64])
                plt.close(fig)
        self.assertLess(*automatic)

    def test_raincloud_orientations_and_summary_labels(self):
        for orientation in ['horizontal', 'vertical']:
            _, ax=raincloud_plot({'A': [1, 2, 3], 'B': [2, 4, 6]}, metrics='spread',
                                 style={'orientation': orientation, 'colors': ['red', 'blue'],
                                        'legend': False, 'value_format': '.1f'})
            ticks=ax.get_yticklabels() if orientation == 'horizontal' else ax.get_xticklabels()
            self.assertEqual([t.get_text() for t in ticks],
                             ['A: n = 3', 'B: n = 3', 'A: avg = 2.0', 'B: avg = 4.0'])
            self.assertEqual([to_rgba(t.get_color()) for t in ticks],
                             [to_rgba('red'), to_rgba('blue')] * 2)
            self.assertIsNone(ax.get_legend())

    def test_upset_optional_layers(self):
        _, (bars, matrix, sets)=upset_plot(self.data, style={
            'show_counts': False, 'show_stripes': False, 'figsize': (7, 5)})
        self.assertFalse(bars.texts)
        self.assertFalse(sets.texts)
        self.assertFalse(matrix.patches)

    def test_shared_style_and_auroc_statistics(self):
        y=[0, 1, 0, 1, 0, 1]
        scores=[.1, .5, .4, .8, .6, .9]
        _, ax=auroc_plot(y, scores, n_bootstrap=10, style={
            'colors': 'purple', 'bootstrap_every': 1, 'font_family': 'DejaVu Sans',
            'label_size': 13, 'tick_size': 8, 'titles': False})
        fpr, tpr, _ = roc_curve(y, scores)
        np.testing.assert_array_equal(ax.lines[-2].get_xydata(), np.c_[fpr, tpr])
        self.assertEqual(ax.xaxis.label.get_fontsize(), 13)
        self.assertEqual(ax.get_title(), '')
        _, hidden=auroc_plot(y, scores, n_bootstrap=10, style={'show_bootstrap': False})
        np.testing.assert_array_equal(ax.collections[0].get_paths()[0].vertices,
                                      hidden.collections[0].get_paths()[0].vertices)
        ax.figure.canvas.draw()
        self.assertAlmostEqual(ax.get_window_extent().width, ax.get_window_extent().height)

    def test_partial_styles_are_validated_and_do_not_mutate_defaults(self):
        original=RAINCLOUD_STYLE.copy()
        style={'orientation': 'vertical', 'colors': 'red'}
        raincloud_plot([1, 2, 3], style=style)
        self.assertEqual(RAINCLOUD_STYLE, original)
        self.assertEqual(style, {'orientation': 'vertical', 'colors': 'red'})
        for bad in [{'orientation': 'diagonal'}, {'dot_size': -2}, {'typo': 1}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                upset_plot(self.data, style=bad)
        self.assertIsNone(UPSET_STYLE['dot_size'])


if __name__ == '__main__':
    unittest.main()
