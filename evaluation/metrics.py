"""Метрики для экспериментов H9/H4/H8."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from evaluation.events import event_prf_overlap


def _valid_arrays(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """RU: Отбрасывает нефинитные score и выравнивает метки.

    EN: Drop non-finite scores and align labels.
    """
    mask = np.isfinite(y_score)
    return y_true[mask].astype(np.int8), y_score[mask].astype(np.float64)


def point_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> dict[str, float]:
    """RU: AUPRC и ROC-AUC по точкам; NaN-оценки отбрасываются.

    EN: Compute point-wise AUPRC and ROC-AUC.
    """

    y_true, y_score = _valid_arrays(y_true, y_score)
    if len(y_true) == 0 or y_true.min() == y_true.max():
        return {
            "auprc": float("nan"),
            "roc_auc": float("nan"),
            "n_points": float(len(y_true)),
        }

    return {
        "auprc": float(average_precision_score(y_true, y_score)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "n_points": float(len(y_true)),
    }


def per_type_metrics(
    y_score: np.ndarray,
    events: list[dict[str, Any]],
    anomaly_types: tuple[str, ...] | list[str] = (
        "point",
        "contextual",
        "collective",
    ),
) -> dict[str, dict[str, float]]:
    """RU: Считает AUPRC/ROC-AUC отдельно по каждому типу аномалий.

Разметка строится из ``events`` (``type``, ``start``, ``stop``): для типа T
положительный класс — точки внутри событий типа T, отрицательный — точки,
не покрытые ни одним событием. Точки других типов исключаются, иначе AUPRC
смешивал бы разные типы. Это вспомогательная метрика: она не заменяет
общий AUPRC из ``summarize`` и не меняет прежние сигнатуры.

    EN: Compute per-anomaly-type AUPRC/ROC-AUC.

Labels come from ``events``: positives are points inside events of the
requested type, negatives are points outside all events; points of other
types are excluded.
    """

    y_score = np.asarray(y_score)
    n_steps = len(y_score)

    covered = np.zeros(n_steps, dtype=bool)
    for event in events:
        start = max(int(event["start"]), 0)
        stop = min(int(event["stop"]), n_steps)
        if stop > start:
            covered[start:stop] = True
    background = ~covered

    result: dict[str, dict[str, float]] = {}
    for kind in anomaly_types:
        mask = np.zeros(n_steps, dtype=bool)
        for event in events:
            if str(event.get("type")) != str(kind):
                continue
            start = max(int(event["start"]), 0)
            stop = min(int(event["stop"]), n_steps)
            if stop > start:
                mask[start:stop] = True

        selected = mask | background
        labels = mask[selected].astype(np.int8)
        point = point_metrics(labels, y_score[selected])
        point["n_positives"] = float(mask.sum())
        result[str(kind)] = point

    return result


def select_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> tuple[float, float]:
    """RU: Подбирает порог по validation по максимуму F1.

    Среди порогов с одинаковым максимальным F1 выбирается наибольший
    (консервативный tie-break: меньше предсказанных тревог). Если
    положительных меток нет, возвращается максимальный балл и F1 = 0.
    Нефинитные score отбрасываются вместе с метками; пустой вход даёт NaN.

    EN: Select the F1-optimal threshold on validation data; ties are resolved
    towards the highest threshold.
    """

    y_true, y_score = _valid_arrays(y_true, y_score)
    if len(y_true) == 0:
        return float("nan"), float("nan")

    positive = y_true == 1
    total_pos = int(positive.sum())
    if total_pos == 0:
        return float(np.max(y_score)), 0.0

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_positive = positive[order].astype(np.int64)
    unique_scores, first_indices = np.unique(sorted_scores, return_index=True)
    cumulative_positive = np.concatenate(([0], np.cumsum(sorted_positive)))
    n_points = int(sorted_scores.size)

    best_threshold = float(unique_scores[-1])
    best_f1 = -1.0
    for threshold, first_index in zip(unique_scores, first_indices):
        first = int(first_index)
        predicted = n_points - first
        tp = total_pos - int(cumulative_positive[first])
        denominator = predicted + total_pos
        score = (2.0 * tp / denominator) if denominator > 0 else 0.0
        if score >= best_f1:
            best_f1 = float(score)
            best_threshold = float(threshold)

    return best_threshold, best_f1


def f1_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """RU: Считает F1, precision и recall при фиксированном пороге.

    EN: Compute F1, precision, and recall at a fixed threshold.
    """
    y_true, y_score = _valid_arrays(y_true, y_score)
    predictions = (y_score >= threshold).astype(np.int8)
    return {
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision": float(
            np.sum((predictions == 1) & (y_true == 1)) / max(np.sum(predictions == 1), 1)
        ),
        "recall": float(
            np.sum((predictions == 1) & (y_true == 1)) / max(np.sum(y_true == 1), 1)
        ),
        "threshold": float(threshold),
    }


def _to_intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    """RU: Превращает бинарную маску в список интервалов [start, stop).

    EN: Convert a binary mask to half-open intervals.
    """

    intervals: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(mask):
        if value and start is None:
            start = index
        elif not value and start is not None:
            intervals.append((start, index))
            start = None
    if start is not None:
        intervals.append((start, len(mask)))
    return intervals


def event_f1(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """RU: Событийный F1 по пересечению интервалов (overlap-вариант).

    Делегирует в ``evaluation.events.event_prf_overlap``: это единая
    семантика «событие найдено при любом пересечении» с максимальным
    паросочетанием, не зависящим от порядка интервалов. Для строгого
    сопоставления по IoU используйте ``evaluation.events.event_prf``.

    EN: Event-level precision/recall/F1 under any-overlap matching; delegates
    to ``evaluation.events.event_prf_overlap``.
    """

    y_true, y_score = _valid_arrays(y_true, y_score)
    true_intervals = _to_intervals(y_true > 0)
    pred_intervals = _to_intervals(y_score >= threshold)
    metrics = event_prf_overlap(pred_intervals, true_intervals)
    return {
        "event_precision": float(metrics["event_precision"]),
        "event_recall": float(metrics["event_recall"]),
        "event_f1": float(metrics["event_f1"]),
        "n_true_events": float(metrics["n_true_events"]),
        "n_pred_events": float(metrics["n_pred_events"]),
    }


def range_precision_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """RU: precision/recall без existence-терма (Tatbul и др., 2018).

    Для порога считаются доли положительных точек:
    ``precision = sum(true & pred) / sum(pred)``,
    ``recall = sum(true & pred) / sum(true)``.
    Это в точности точечные precision/recall по бинарным маскам; диапазоны
    используются только для счётчиков событий ``n_true_events``/``n_pred_events``.
    Историческое имя ``range_*`` сохранено для совместимости: метрика не
    выполняет событийное сопоставление по IoU и без existence-терма не штрафует
    фрагментацию сверх точечной PR-кривой.
    """
    true_intervals = _to_intervals(np.asarray(y_true) > 0)
    pred_intervals = _to_intervals(np.asarray(y_score) >= threshold)
    true_mask = np.asarray(y_true) > 0
    pred_mask = np.asarray(y_score) >= threshold
    overlap = float(np.sum(true_mask & pred_mask))
    total_true = float(true_mask.sum())
    total_pred = float(pred_mask.sum())
    precision = overlap / total_pred if total_pred > 0 else 0.0
    recall = overlap / total_true if total_true > 0 else 0.0
    return {
        "range_precision": float(precision),
        "range_recall": float(recall),
        "range_f1": float(
            2 * precision * recall / max(precision + recall, 1e-9)
        ),
        "n_true_events": float(len(true_intervals)),
        "n_pred_events": float(len(pred_intervals)),
    }


def range_pr_auc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    max_thresholds: int = 200,
) -> float:
    """RU: PR-AUC без existence-терма (Tatbul и др., 2018).

    Историческое имя ``range_pr_auc`` сохранено для совместимости с JSON.
    Для порога precision и recall совпадают с точечными долями
    ``|T∩P|/|P|`` и ``|T∩P|/|T|`` (диапазоны не участвуют в сопоставлении).
    Кривая строится по ``max_thresholds`` квантилям score, поэтому при
    ``max_thresholds >= числа уникальных score`` результат совпадает с
    ``sklearn.metrics.average_precision_score``. Это не событийная метрика
    с IoU-сопоставлением и не existence-терм Tatbul.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    finite = np.isfinite(y_score)
    y_true = y_true[finite]
    y_score = y_score[finite]
    positive = y_true > 0
    if y_score.size == 0 or not positive.any():
        return float("nan")
    thresholds = np.unique(
        np.quantile(y_score, np.linspace(0.0, 1.0, max_thresholds))
    )[::-1]
    total_true = float(positive.sum())
    previous_recall = 0.0
    area = 0.0
    for threshold in thresholds:
        predicted = y_score >= threshold
        total_pred = float(predicted.sum())
        tp = float(np.sum(predicted & positive))
        recall = tp / total_true
        if recall > previous_recall:
            precision = tp / total_pred if total_pred > 0 else 0.0
            area += (recall - previous_recall) * precision
            previous_recall = recall
    return float(area)


def threshold_for_alarm_budget(
    y_score: np.ndarray,
    budget_per_1000: float,
) -> tuple[float, float]:
    """RU: максимальный порог, при котором число тревог не превышает бюджет.

    Тревога — предсказанный интервал. NaN-точки остаются на временной оси
    (разрывают интервал и не считаются тревогами), а частота тревог
    считается от полной длины ряда. Возвращает (порог, тревог на 1000 точек).
    """
    y_score = np.asarray(y_score, dtype=float)
    n_points = int(y_score.size)
    if n_points == 0:
        return float("nan"), float("nan")
    finite_values = y_score[np.isfinite(y_score)]
    if finite_values.size == 0:
        return float("nan"), float("nan")
    allowed = max(0, int(round(budget_per_1000 * n_points / 1000.0)))
    if allowed == 0:
        return float("inf"), 0.0
    candidates = np.unique(finite_values)[::-1]
    best_threshold = float("inf")
    for threshold in candidates:
        mask = np.isfinite(y_score) & (y_score >= threshold)
        alarms = len(_to_intervals(mask))
        if alarms <= allowed:
            best_threshold = float(threshold)
            break
    if not np.isfinite(best_threshold):
        return float("inf"), 0.0
    mask = np.isfinite(y_score) & (y_score >= best_threshold)
    alarms = len(_to_intervals(mask))
    rate = 1000.0 * alarms / n_points
    return best_threshold, float(rate)


def detection_delay(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """RU: задержка до первой тревоги внутри истинного события."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    delays: list[float] = []
    for start, stop in _to_intervals(y_true > 0):
        window = y_score[start:stop]
        hits = np.where(window >= threshold)[0]
        if len(hits):
            delays.append(float(hits[0]))
    if not delays:
        return {
            "delay_median": float("nan"),
            "delay_mean": float("nan"),
            "n_matched": 0.0,
        }
    return {
        "delay_median": float(np.median(delays)),
        "delay_mean": float(np.mean(delays)),
        "n_matched": float(len(delays)),
    }


def summarize(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """RU: Считает полный набор метрик для одного прогона.

    EN: Compute the full metric set for one run.
    """
    result: dict[str, Any] = {}
    result.update(point_metrics(y_true, y_score))
    result.update(f1_at_threshold(y_true, y_score, threshold))
    result.update(event_f1(y_true, y_score, threshold))
    result["range_auprc"] = range_pr_auc(y_true, y_score)
    return result
