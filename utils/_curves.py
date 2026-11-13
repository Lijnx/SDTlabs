"""Общие расчеты ROC/PR и стратифицированного бутстрэпа."""

from collections.abc import Mapping

import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def prepare_scores(y_true, scores):
    y = np.asarray(y_true)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError('y_true must contain both classes 0 and 1')
    models = scores if isinstance(scores, Mapping) else {'Модель': scores}
    models = {name: np.asarray(score, dtype=float) for name, score in models.items()}
    if not models or any(score.shape != y.shape or not np.isfinite(score).all()
                         for score in models.values()):
        raise ValueError('scores must be finite and have the same shape as y_true')
    return y, models


def roc_values(y, score):
    fpr, tpr, _ = roc_curve(y, score)
    return fpr, tpr, auc(fpr, tpr)


def pr_values(y, score):
    precision, recall, _ = precision_recall_curve(y, score)
    ap = -np.sum(np.diff(recall) * precision[:-1])
    return recall[::-1], precision[::-1], ap


def point_values(y, score, threshold):
    """Координаты рабочей точки ROC: FPR, TPR."""
    predicted = score >= threshold
    return np.array([predicted[y == cls].mean() for cls in [0, 1]])


def bootstrap_curves(y_true, score, *, n_bootstrap=500, confidence=.95, seed=0,
                     bootstrap_every=10, copies=None, curves=('roc', 'pr'), threshold=None):
    """Рассчитать выбранные кривые; copies сохраняет копии объекта вместе.

    Результат: grid и словари roc/pr с value, ci, band, lines.
    Для ROC используется AUROC, для PR - Average Precision.
    threshold добавляет point с FPR/TPR и CI на тех же выборках.
    """
    if n_bootstrap < 1 or not 0 < confidence < 1 or bootstrap_every < 1:
        raise ValueError('invalid bootstrap count, confidence or bootstrap_every')
    if not curves or not set(curves) <= {'roc', 'pr'}:
        raise ValueError('curves must select roc and/or pr')
    if threshold is not None and not np.isfinite(threshold):
        raise ValueError('threshold must be finite')
    y, models = prepare_scores(y_true, score)
    score = models['Модель']
    if copies is not None:
        copies = np.asarray(copies)
    grid = np.linspace(0, 1, 501)
    groups = [np.flatnonzero(y == cls) for cls in [0, 1]]
    rng = np.random.default_rng(seed)
    functions = {'roc': roc_values, 'pr': pr_values}
    samples = {name: np.empty((n_bootstrap, len(grid))) for name in curves}
    areas = {name: np.empty(n_bootstrap) for name in curves}
    points = np.empty((n_bootstrap, 2)) if threshold is not None else None
    for b in range(n_bootstrap):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        if copies is not None:
            indices = np.repeat(indices, copies[indices])
        if points is not None:
            points[b] = point_values(y[indices], score[indices], threshold)
        for name in curves:
            x, values, areas[name][b] = functions[name](y[indices], score[indices])
            samples[name][b] = (np.interp(grid, x, values) if name == 'roc'
                                else values[np.searchsorted(x, grid, side='left')])
    quantiles = [(1 - confidence) / 2, (1 + confidence) / 2]
    evaluation = np.arange(len(y)) if copies is None else np.repeat(np.arange(len(y)), copies)
    result = {'grid': grid}
    if points is not None:
        result['point'] = {'threshold': threshold, 'confidence': confidence,
                           'value': point_values(y[evaluation], score[evaluation], threshold),
                           'ci': np.quantile(points, quantiles, axis=0)}
    for name in curves:
        result[name] = {'value': functions[name](y[evaluation], score[evaluation])[2],
                        'ci': np.quantile(areas[name], quantiles),
                        'band': np.quantile(samples[name], quantiles, axis=0),
                        'lines': samples[name][::bootstrap_every].copy()}
    return result
