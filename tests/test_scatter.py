"""Regression intervals, square axes and shared ranges across SubFigures."""

import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from utils import (AUROC_STYLE, RAINCLOUD_STYLE, SCATTER_STYLE, UPSET_STYLE,
                   scatter_plot)


class ScatterTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_known_ols_fit_and_intervals(self):
        x=np.arange(-2., 3.)
        y=1 + 2*x + np.array([1, -2, 2, -2, 1])
        _, ax=scatter_plot(x, y, style={
            'show_regression': True, 'show_confidence': True, 'show_prediction': True})
        line=ax.lines[0]
        np.testing.assert_allclose(line.get_ydata(), 1 + 2*line.get_xdata(), atol=1e-12)
        # Orthogonal residuals give SSE=14, df=3, Sxx=10. At x=0, h=1/5.
        critical=3.182446305284263
        expected_ci=critical*np.sqrt(14/15)
        expected_pi=critical*np.sqrt(14/3 * 1.2)
        prediction, confidence=ax.collections[1:]
        for band, half in [(confidence, expected_ci), (prediction, expected_pi)]:
            vertices=band.get_paths()[0].vertices
            center=vertices[np.isclose(vertices[:, 0], 0), 1]
            self.assertAlmostEqual(center.min(), 1-half, places=7)
            self.assertAlmostEqual(center.max(), 1+half, places=7)
        self.assertGreater(expected_pi, expected_ci)

    def test_shared_auto_ranges_across_subfigures(self):
        fig=plt.figure(figsize=(12, 4), layout='constrained')
        left, right=fig.subfigures(1, 2)
        a, b=left.subplots(), right.subplots()
        scatter_plot([0, 1], [2, 3], ax=a)
        scatter_plot([100, 200], [0, 1], ax=b)
        np.testing.assert_allclose(a.get_xlim(), [-10, 210])
        np.testing.assert_allclose(a.get_ylim(), [-.15, 3.15])
        self.assertEqual(a.get_xlim(), b.get_xlim())
        self.assertEqual(a.get_ylim(), b.get_ylim())
        fig.canvas.draw()
        for ax in [a, b]:
            box=ax.get_window_extent()
            self.assertAlmostEqual(box.width, box.height, places=6)

    def test_explicit_ranges_priority_conflicts_and_opt_out(self):
        fig, axes=plt.subplots(1, 3, figsize=(12, 4))
        scatter_plot([0, 1], [0, 1], style={'xlim': (0, 10)}, ax=axes[0])
        scatter_plot([10, 20], [1, 2], ax=axes[1])
        self.assertEqual(axes[1].get_xlim(), (0, 10))
        with self.assertRaisesRegex(ValueError, 'conflicting xlim'):
            scatter_plot([1, 2], [1, 2], style={'xlim': (0, 20)}, ax=axes[2])
        scatter_plot([100, 200], [0, 1], style={'share_limits': False}, ax=axes[2])
        self.assertNotEqual(axes[0].get_xlim(), axes[2].get_xlim())

    def test_marker_styles_outlines_levels_and_independent_bands(self):
        _, ax=scatter_plot(np.tile([1, 2, 3, 4], 2), [1, 3, 2, 4, 4, 2, 3, 1],
                           groups=['A']*4+['B']*4, style={
            'colors': {'A': 'red', 'B': 'blue'}, 'markers': {'A': 'o', 'B': 's'},
            'point_size': 49, 'alpha': .35, 'edge_color': 'black', 'edge_width': .5,
            'show_confidence': True, 'confidence_alpha': .3, 'confidence_width': 1.7,
            'level': 2, 'level_axis': 'x', 'level_style': ':', 'level_alpha': .4})
        circles, band_a, squares, band_b=ax.collections
        self.assertNotEqual(len(circles.get_paths()[0].vertices), len(squares.get_paths()[0].vertices))
        for dots in [circles, squares]:
            np.testing.assert_array_equal(dots.get_sizes(), [49])
            np.testing.assert_array_equal(dots.get_linewidths(), [.5])
            self.assertEqual(dots.get_alpha(), .35)
        for band in [band_a, band_b]:
            self.assertEqual(band.get_alpha(), .3)
            np.testing.assert_array_equal(band.get_linewidths(), [1.7])
        self.assertEqual(len(ax.lines), 1)  # reference level; OLS line is disabled
        np.testing.assert_array_equal(ax.lines[0].get_xdata(), [2, 2])

    def test_missing_pairs_and_degenerate_fits(self):
        _, ax=scatter_plot([1, np.nan, 3, 4], [2, 3, np.nan, 8])
        self.assertEqual(len(ax.collections[0].get_offsets()), 2)
        with self.assertWarnsRegex(UserWarning, 'regression omitted'):
            _, ax=scatter_plot([1, 1, 1], [1, 2, 3], style={'show_regression': True})
        self.assertEqual(len(ax.lines), 0)
        with self.assertWarnsRegex(UserWarning, 'intervals omitted'):
            _, ax=scatter_plot([1, 2], [1, 2], style={
                'show_regression': True, 'show_prediction': True})
        self.assertEqual(len(ax.lines), 1)
        self.assertEqual(len(ax.collections), 1)

    def test_arial_default_and_project_font(self):
        for style in [SCATTER_STYLE, AUROC_STYLE, UPSET_STYLE, RAINCLOUD_STYLE]:
            self.assertEqual(style['font_family'], 'Arial')
        path=font_manager.findfont('Arial', fallback_to_default=False)
        self.assertIn('utils/fonts', path.replace('\\', '/'))
        _, ax=scatter_plot([1, 2], [3, 4], style={'title': 'Arial'})
        self.assertEqual(ax.title.get_fontfamily(), ['Arial'])

    def test_invalid_inputs(self):
        for x,y,kwargs in [([1], [1, 2], {}), ([np.nan], [1], {}),
                           ([1, np.inf], [1, 2], {}),
                           ([1, 2], [1, 2], {'groups': ['A']}),
                           ([1, 2], [1, 2], {'confidence': 1}),
                           ([1, 2], [1, 2], {'style': {'xlim': (2, 1)}})]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                scatter_plot(x,y,**kwargs)


if __name__=='__main__':
    unittest.main()
