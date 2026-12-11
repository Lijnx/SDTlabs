"""Проверки общих графических слоев без запуска ноутбуков."""

import unittest

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from sklearn.metrics import confusion_matrix, roc_auc_score

from utils import (SCATTER_STYLE, auroc_plot, bootstrap_curves, contour_plot,
                   correlation_plot, pair_plot, scatter_plot)


class PlottingTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_scatter_centers_use_all_copies(self):
        x, y = [0, 0, 2, 4, 6], [0, 0, 2, 0, 2]
        groups = [0, 0, 0, 1, 1]
        style = {'deduplicate': True, 'show_centers': True, 'connect_centers': True,
                 'show_midpoint': True, 'show_total_center': True}
        original = SCATTER_STYLE.copy()
        _, ax = scatter_plot(x, y, groups=groups, style=style)
        lines = {line.get_label(): line for line in ax.lines}
        np.testing.assert_allclose(lines['Отрезок центров'].get_xydata(), [[2 / 3, 2 / 3], [5, 1]])
        np.testing.assert_allclose(lines['Общий центр'].get_xydata(), [[12 / 5, 4 / 5]])
        np.testing.assert_allclose(lines['Середина отрезка'].get_xydata(), [[17 / 6, 5 / 6]])
        self.assertEqual(len(ax.collections[0].get_offsets()), 2)
        self.assertGreater(lines['Отрезок центров'].get_zorder(), ax.collections[0].get_zorder())
        self.assertEqual(SCATTER_STYLE, original)

    def test_scatter_lines_highlights_and_bounds(self):
        _, ax = scatter_plot([0, 1], [0, 1], lines={'Модель': ([0, 1], [-2, 3])},
                             highlights={'Выброс': (5, 4)}, style={'share_limits': False})
        self.assertLess(ax.get_ylim()[0], -2)
        self.assertGreater(ax.get_ylim()[1], 4)
        self.assertGreater(ax.get_xlim()[1], 5)
        self.assertIn('Модель', [text.get_text() for text in ax.legend_.get_texts()])
        self.assertIn('Выброс', [text.get_text() for text in ax.legend_.get_texts()])
        with self.assertRaises(ValueError):
            scatter_plot([0, 1], [0, 1], style={'connect_centers': True})

    def test_scatter_legend_filter_preserves_user_selection(self):
        selected = ['Центры классов', 'Середина отрезка', 'Общий центр']
        _, ax = contour_plot(lambda X: X[:, 0] - X[:, 1], xlim=(-1, 3), ylim=(-1, 3))
        scatter_plot([0, 1, 1, 2], [0, 1, 0, 2], groups=[0, 0, 1, 1], ax=ax,
                     style={'show_centers': True, 'show_midpoint': True, 'show_total_center': True,
                            'legend_location': 'lower right', 'legend_labels': selected})
        self.assertEqual([text.get_text() for text in ax.legend_.get_texts()], selected)
        scatter_plot([0, 1], [0, 1], ax=ax, style={'legend_labels': []})
        self.assertIsNone(ax.legend_)

    def test_contour_slice_and_layered_legend(self):
        seen = []

        def response(X):
            seen.append(X.copy())
            return X[:, 1] + X[:, 3] - 2

        _, ax = scatter_plot([0, 1], [0, 1], style={'legend': False})
        contour_plot(response, ax=ax, fixed=[7, 0, 9, 0], features=(1, 3),
                     xlim=(-1, 3), ylim=(-1, 3), resolution=12, levels=[-1, 1],
                     style={'boundary_label': 'Решение'})
        self.assertEqual(seen[0].shape, (144, 4))
        np.testing.assert_array_equal(seen[0][:, 0], 7)
        np.testing.assert_array_equal(seen[0][:, 2], 9)
        self.assertEqual(ax.get_xlim(), (-1, 3))
        self.assertIn('Решение', [text.get_text() for text in ax.legend_.get_texts()])
        self.assertIn('Данные', [text.get_text() for text in ax.legend_.get_texts()])

    def test_contour_ready_grid_and_missing_boundary(self):
        xx, yy = np.meshgrid(np.arange(3), np.arange(3))
        _, ax = contour_plot((xx, yy, np.ones_like(xx)), levels=[-1, 0, 2],
                             style={'show_missing_boundary': True})
        self.assertIsNone(ax.legend_)
        self.assertEqual(len(ax.texts), 1)
        with self.assertRaises(ValueError):
            contour_plot(lambda X: X[:, 0], xlim=(1, -1), ylim=(-1, 1))
        with self.assertRaises(ValueError):
            contour_plot(lambda X: X, xlim=(-1, 1), ylim=(-1, 1))

    def test_correlation_matches_pandas(self):
        data = pd.DataFrame({'A': [1, 2, 3, 4], 'B': [4, 1, 3, 2]})
        for method in ['pearson', 'spearman']:
            _, ax = correlation_plot(data, method=method, style={'colorbar': False})
            np.testing.assert_allclose(ax.images[0].get_array(), data.corr(method=method))
            self.assertEqual(len(ax.texts), 4)

    def test_contour_boundary_coordinates(self):
        _, ax = contour_plot(lambda X: X[:, 0] + 2 * X[:, 1] - 1,
                             xlim=(-2, 2), ylim=(-2, 2), style={'fill': False})
        vertices = ax.lines[0].get_xydata()
        np.testing.assert_allclose(vertices[:, 0] + 2 * vertices[:, 1], 1, atol=1e-12)

    def test_contour_legend_avoids_boundary(self):
        fig, ax = contour_plot(lambda X: X[:, 0] - .8, xlim=(-1, 1), ylim=(-1, 1))
        fig.canvas.draw()
        boundary = ax.lines[0]
        path = boundary.get_transform().transform_path(boundary.get_path())
        self.assertFalse(path.intersects_bbox(ax.legend_.get_window_extent(), filled=False))

    def test_pair_blocks_shared_legend_and_kde(self):
        data = pd.DataFrame({'A': [0, 1, 2, 3, 4, 5], 'B': [1, 2, 1, 4, 3, 6]})
        fig, axes = pair_plot(data, rows=['A'], columns=['A', 'B'], groups=[0, 0, 0, 1, 1, 1],
                              style={'title': 'Пары'})
        self.assertEqual(axes.shape, (1, 2))
        self.assertEqual(len(fig.subfigs[0].legends), 1)
        self.assertIsNone(axes[0, 1].legend_)
        self.assertEqual(axes[0, 0].get_ylabel(), 'Плотность')
        self.assertEqual(len(axes[0, 0].lines), 2)
        self.assertNotEqual(axes[0, 1].get_xlabel(), '')
        fig.canvas.draw()
        fig, _ = pair_plot(data, features=['A'], groups=[0, 0, 0, 1, 1, 1],
                           style={'legend_labels': ['1']})
        self.assertEqual([text.get_text() for text in fig.subfigs[0].legends[0].get_texts()], ['1'])

    def test_bootstrap_point_on_same_resamples(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        score = np.array([-.5, .3, .7, -.2, .8, .9])
        copies = np.array([1, 2, 1, 2, 1, 3])
        plain = bootstrap_curves(y, score, n_bootstrap=30, seed=7, copies=copies)
        summary = bootstrap_curves(y, score, n_bootstrap=30, seed=7, copies=copies, threshold=.4)
        for curve in ['roc', 'pr']:
            for field in ['value', 'ci', 'band', 'lines']:
                np.testing.assert_array_equal(plain[curve][field], summary[curve][field])
        indices = np.repeat(np.arange(len(y)), copies)
        tn, fp, fn, tp = confusion_matrix(y[indices], score[indices] >= .4).ravel()
        np.testing.assert_allclose(summary['point']['value'], [fp / (tn + fp), tp / (tp + fn)])
        self.assertAlmostEqual(summary['roc']['value'], roc_auc_score(y[indices], score[indices]))
        rng = np.random.default_rng(7)
        samples = []
        groups = [np.flatnonzero(y == cls) for cls in [0, 1]]
        for _ in range(30):
            selected = np.concatenate([rng.choice(group, len(group)) for group in groups])
            selected = np.repeat(selected, copies[selected])
            samples.append([(score[selected][y[selected] == cls] >= .4).mean() for cls in [0, 1]])
        np.testing.assert_allclose(summary['point']['ci'], np.quantile(samples, [.025, .975], axis=0))

    def test_roc_optional_point_and_precomputed_validation(self):
        y, score = [0, 0, 1, 1], [-1, .2, -.3, 1]
        summary = bootstrap_curves(y, score, threshold=0, n_bootstrap=20, curves=('roc',))
        _, ax = auroc_plot(y, score, bootstrap={'Модель': summary})
        self.assertTrue(any('Se =' in text.get_text() for text in ax.legend_.get_texts()))
        with self.assertRaises(ValueError):
            auroc_plot(y, score, bootstrap={'Модель': summary}, threshold=.5)
        _, ax = auroc_plot(y, score, n_bootstrap=0, threshold=0)
        self.assertTrue(any('Se =' in text.get_text() for text in ax.legend_.get_texts()))
        _, ax = auroc_plot(y, score, n_bootstrap=0)
        self.assertFalse(any('Se =' in text.get_text() for text in ax.legend_.get_texts()))

    def test_roc_multiple_thresholds(self):
        y = [0, 0, 1, 1]
        score = np.array([-1, .2, -.3, 1])
        _, ax = auroc_plot(y, {'Score': score, 'Вероятность': (score + 1) / 2},
                           threshold={'Score': 0, 'Вероятность': .5}, n_bootstrap=20,
                           style={'colors': {'Score': 'blue', 'Вероятность': 'red'},
                                  'point_color': {'Score': 'blue'},
                                  'point_marker': {'Вероятность': 's'}})
        points = [line for line in ax.lines if 'Se =' in line.get_label()]
        curves = [line for line in ax.lines if 'AUROC' in line.get_label()][:2]
        self.assertEqual(len(points), 2)
        np.testing.assert_array_equal(points[0].get_xydata(), points[1].get_xydata())
        self.assertEqual([to_rgba(line.get_color()) for line in points],
                         [to_rgba(line.get_color()) for line in curves])
        self.assertEqual([line.get_marker() for line in points], ['o', 's'])


if __name__ == '__main__':
    unittest.main()
