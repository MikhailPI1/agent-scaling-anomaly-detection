"""Метрики для экспериментов H9/H4/H8."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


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

    EN: Select the F1-optimal threshold on validation data.
    """

    y_true, y_score = _valid_arrays(y_true, y_score)
    if len(y_true) == 0:
        return float("nan"), float("nan")

    candidates = np.unique(y_score)
    best_threshold = float(candidates[0])
    best_f1 = -1.0

    for threshold in candidates:
        predictions = (y_score >= threshold).astype(np.int8)
        score = f1_score(y_true, predictions, zero_division=0)
        if score > best_f1:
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
    """RU: Событийный F1: предсказанные интервалы сопоставляются с истинными.

Сопоставление жадное: событие считается найденным, если интервалы
пересекаются. Это простая версия; для отчёта можно ужесточить IoU.

    EN: Compute event-level precision, recall, and F1.
    """

    y_true, y_score = _valid_arrays(y_true, y_score)
    true_intervals = _to_intervals(y_true > 0)
    pred_intervals = _to_intervals(y_score >= threshold)

    used_true: set[int] = set()
    matched = 0
    for pred_start, pred_stop in pred_intervals:
        for index, (true_start, true_stop) in enumerate(true_intervals):
            if index in used_true:
                continue
            if pred_start < true_stop and true_start < pred_stop:
                used_true.add(index)
                matched += 1
                break

    precision = matched / max(len(pred_intervals), 1)
    recall = matched / max(len(true_intervals), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "n_true_events": float(len(true_intervals)),
        "n_pred_events": float(len(pred_intervals)),
    }


def _overlap(
    true_intervals: list[tuple[int, int]],
    pred_intervals: list[tuple[int, int]],
) -> tuple[float, float, float]:
    """RU: суммарное перекрытие, длины истинных и предсказанных интервалов."""
    total_true = float(sum(stop - start for start, stop in true_intervals))
    total_pred = float(sum(stop - start for start, stop in pred_intervals))
    overlap = 0.0
    for pred_start, pred_stop in pred_intervals:
        for true_start, true_stop in true_intervals:
            overlap += max(
                0.0,
                float(min(pred_stop, true_stop) - max(pred_start, true_start)),
            )
    return overlap, total_true, total_pred


def range_precision_recall(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """RU: range-based precision/recall (Tatbul и др., 2018) без existence-терма.

    Событие считается частично найденным пропорционально перекрытию интервалов.
    Такой вариант устойчив к фрагментации: короткие всплески дают малый recall,
    а не «есть/нет события».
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
    """RU: range-based PR-AUC без existence-терма (Tatbul и др., 2018).

    Для каждого порога precision = |T∩P|/|P|, recall = |T∩P|/|T|,
    где T и P — множества положительных точек истинных и предсказанных
    событий (перекрытие интервалов по длине). Это НЕ взаимно-однозначное
    событийное сопоставление по IoU: интервалы здесь нужны только для
    подсчёта длин, а интеграл строится по 200 квантилям score.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    finite = np.isfinite(y_score)
    y_true = y_true[finite]
    y_score = y_score[finite]
    if len(y_true) == 0 or not (y_true > 0).any():
        return float("nan")
    thresholds = np.unique(
        np.quantile(y_score, np.linspace(0.0, 1.0, max_thresholds))
    )[::-1]
    previous_recall = 0.0
    area = 0.0
    for threshold in thresholds:
        metrics = range_precision_recall(y_true, y_score, float(threshold))
        recall = metrics["range_recall"]
        precision = metrics["range_precision"]
        if recall > previous_recall:
            area += (recall - previous_recall) * precision
            previous_recall = recall
    return float(area)


def threshold_for_alarm_budget(
    y_score: np.ndarray,
    budget_per_1000: float,
) -> tuple[float, float]:
    """RU: максимальный порог, при котором число тревог не превышает бюджет.

    Тревога — предсказанный интервал. Возвращает (порог, тревог на 1000 точек).
    """
    y_score = np.asarray(y_score)
    finite = y_score[np.isfinite(y_score)]
    if len(finite) == 0:
        return float("nan"), float("nan")
    allowed = max(0, int(round(budget_per_1000 * len(finite) / 1000.0)))
    if allowed == 0:
        return float("inf"), 0.0
    candidates = np.unique(finite)[::-1]
    best_threshold = float("inf")
    for threshold in candidates:
        alarms = len(_to_intervals(finite >= threshold))
        if alarms <= allowed:
            best_threshold = float(threshold)
            break
    if not np.isfinite(best_threshold):
        return float("inf"), 0.0
    alarms = len(_to_intervals(finite >= best_threshold))
    rate = 1000.0 * alarms / len(finite)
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
