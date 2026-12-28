"""Событийная постобработка score и событийные метрики.

Модуль отвечает за то, что происходит *после* обучения:
- сглаживание score;
- пороговая маска;
- склейка коротких разрывов и удаление слишком коротких событий;
- сопоставление предсказанных событий с истинными по IoU;
- event precision/recall/F1 и частота тревог.

Все функции работают с одномерным score-рядом длины T; NaN-точки
(например, первые L-1 точек ряда) не считаются аномалиями.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

Interval = tuple[int, int]


def smooth_scores(
    score: np.ndarray,
    window: int = 1,
    method: str = "median",
) -> np.ndarray:
    """Сглаживает score скользящим окном, сохраняя NaN-позиции.

    NaN не участвуют в агрегате, но их позиции остаются NaN, чтобы
    «холодный старт» окна не превращался в ложную тревогу.
    """

    values = np.asarray(score, dtype=float)
    if window <= 1:
        return values.copy()
    if window % 2 == 0:
        raise ValueError("window должен быть нечётным")
    if method not in {"median", "mean"}:
        raise ValueError("method должен быть 'median' или 'mean'")

    finite = np.isfinite(values)
    padded = np.pad(values, window // 2, constant_values=np.nan)
    view = np.lib.stride_tricks.sliding_window_view(padded, window)
    with np.errstate(invalid="ignore"):
        if method == "median":
            smoothed = np.nanmedian(view, axis=1)
        else:
            smoothed = np.nanmean(view, axis=1)
    smoothed[~finite] = np.nan
    return smoothed


def mask_to_events(mask: np.ndarray) -> list[Interval]:
    """Превращает бинарную маску в список полуинтервалов [start, stop)."""

    values = np.asarray(mask, dtype=bool)
    if values.ndim != 1:
        raise ValueError("mask должна быть одномерной")
    if values.size == 0:
        return []
    padded = np.concatenate(([False], values, [False])).astype(np.int8)
    changes = np.flatnonzero(np.diff(padded))
    starts = changes[0::2]
    stops = changes[1::2]
    return [(int(start), int(stop)) for start, stop in zip(starts, stops)]


def events_to_mask(events: Iterable[Interval], n_steps: int) -> np.ndarray:
    """Обратное преобразование интервалов в маску."""

    mask = np.zeros(int(n_steps), dtype=bool)
    for start, stop in events:
        start = max(int(start), 0)
        stop = min(int(stop), int(n_steps))
        if stop > start:
            mask[start:stop] = True
    return mask


def merge_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Склеивает два события, если разрыв между ними не больше max_gap."""

    values = np.asarray(mask, dtype=bool)
    if max_gap <= 0 or not values.any():
        return values.copy()
    events = mask_to_events(values)
    merged: list[Interval] = []
    for start, stop in events:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], stop)
        else:
            merged.append((start, stop))
    return events_to_mask(merged, values.size)


def drop_short_events(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Удаляет события короче min_len точек."""

    values = np.asarray(mask, dtype=bool)
    if min_len <= 1 or not values.any():
        return values.copy()
    kept = [
        (start, stop)
        for start, stop in mask_to_events(values)
        if stop - start >= min_len
    ]
    return events_to_mask(kept, values.size)


def threshold_mask(score: np.ndarray, threshold: float) -> np.ndarray:
    """Маска score >= threshold; NaN всегда False."""

    values = np.asarray(score, dtype=float)
    return np.isfinite(values) & (values >= float(threshold))


def postprocess_mask(
    score: np.ndarray,
    threshold: float,
    smooth_window: int = 1,
    min_len: int = 1,
    max_gap: int = 0,
    smooth_method: str = "median",
) -> np.ndarray:
    """Полный конвейер: сглаживание -> порог -> склейка -> минимальная длина."""

    smoothed = smooth_scores(score, smooth_window, smooth_method)
    mask = threshold_mask(smoothed, threshold)
    mask = merge_gaps(mask, max_gap)
    mask = drop_short_events(mask, min_len)
    return mask


def predicted_events(
    score: np.ndarray,
    threshold: float,
    smooth_window: int = 1,
    min_len: int = 1,
    max_gap: int = 0,
    smooth_method: str = "median",
) -> list[Interval]:
    """Возвращает список событий после постобработки."""

    return mask_to_events(
        postprocess_mask(
            score,
            threshold,
            smooth_window=smooth_window,
            min_len=min_len,
            max_gap=max_gap,
            smooth_method=smooth_method,
        )
    )


def interval_iou(left: Interval, right: Interval) -> float:
    """IoU двух полуинтервалов."""

    left_start, left_stop = left
    right_start, right_stop = right
    intersection = max(0, min(left_stop, right_stop) - max(left_start, right_start))
    if intersection == 0:
        return 0.0
    union = (left_stop - left_start) + (right_stop - right_start) - intersection
    return float(intersection) / float(union)


def match_events(
    predicted: Sequence[Interval],
    true: Sequence[Interval],
    iou_threshold: float = 0.5,
) -> list[tuple[int, int, float]]:
    """Жадное сопоставление один-к-одному по убыванию IoU.

    Возвращает список (pred_index, true_index, iou). Пара считается
    найденной только при IoU >= iou_threshold.
    """

    if not predicted or not true:
        return []
    pairs: list[tuple[float, int, int]] = []
    for pred_index, pred in enumerate(predicted):
        for true_index, target in enumerate(true):
            iou = interval_iou(pred, target)
            if iou >= iou_threshold:
                pairs.append((iou, pred_index, true_index))
    pairs.sort(reverse=True)
    used_pred: set[int] = set()
    used_true: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    for iou, pred_index, true_index in pairs:
        if pred_index in used_pred or true_index in used_true:
            continue
        used_pred.add(pred_index)
        used_true.add(true_index)
        matched.append((pred_index, true_index, iou))
    return matched


def event_prf(
    predicted: Sequence[Interval],
    true: Sequence[Interval],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """Event precision/recall/F1 при матчинге по IoU."""

    matched = match_events(predicted, true, iou_threshold)
    n_matched = len(matched)
    precision = n_matched / max(len(predicted), 1)
    recall = n_matched / max(len(true), 1)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "n_pred_events": float(len(predicted)),
        "n_true_events": float(len(true)),
        "n_matched": float(n_matched),
    }


def match_events_overlap(
    predicted: Sequence[Interval],
    true: Sequence[Interval],
) -> list[tuple[int, int]]:
    """Максимальное паросочетание один-к-одному при любом пересечении.

    Возвращает пары ``(pred_index, true_index)``. Алгоритм Куна не зависит
    от порядка интервалов и даёт максимальное число найденных событий.
    """
    n_true = len(true)
    if n_true == 0 or not predicted:
        return []
    adjacency: list[list[int]] = []
    for pred_start, pred_stop in predicted:
        neighbours = []
        for true_index, (true_start, true_stop) in enumerate(true):
            if pred_start < true_stop and true_start < pred_stop:
                neighbours.append(true_index)
        adjacency.append(neighbours)

    match_true = [-1] * n_true
    match_pred = [-1] * len(predicted)

    def try_assign(pred_index: int, visited: list[bool]) -> bool:
        for true_index in adjacency[pred_index]:
            if visited[true_index]:
                continue
            visited[true_index] = True
            if match_true[true_index] == -1 or try_assign(
                match_true[true_index], visited
            ):
                match_true[true_index] = pred_index
                match_pred[pred_index] = true_index
                return True
        return False

    for pred_index in range(len(predicted)):
        try_assign(pred_index, [False] * n_true)

    return [
        (pred_index, true_index)
        for pred_index, true_index in enumerate(match_pred)
        if true_index != -1
    ]


def event_prf_overlap(
    predicted: Sequence[Interval],
    true: Sequence[Interval],
) -> dict[str, float]:
    """Overlap-метрика: событие найдено при любом пересечении интервалов.

    Сопоставление — максимальное паросочетание (``match_events_overlap``),
    поэтому результат не зависит от порядка событий.
    """
    matched = len(match_events_overlap(predicted, true))
    precision = matched / max(len(predicted), 1) if true else 0.0
    recall = matched / max(len(true), 1) if predicted else 0.0
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)
    return {
        "event_precision": float(precision),
        "event_recall": float(recall),
        "event_f1": float(f1),
        "n_pred_events": float(len(predicted)),
        "n_true_events": float(len(true)),
        "n_matched": float(matched),
    }


def alarm_rate_per_1000(events: Sequence[Interval], n_steps: int) -> float:
    """Число событий на 1000 точек."""

    if n_steps <= 0:
        return float("nan")
    return float(len(events)) * 1000.0 / float(n_steps)


@dataclass(frozen=True)
class PostprocessConfig:
    """Параметры событийной постобработки."""

    threshold: float
    smooth_window: int = 1
    min_len: int = 1
    max_gap: int = 0
    smooth_method: str = "median"

    def apply(self, score: np.ndarray) -> np.ndarray:
        return postprocess_mask(
            score,
            threshold=self.threshold,
            smooth_window=self.smooth_window,
            min_len=self.min_len,
            max_gap=self.max_gap,
            smooth_method=self.smooth_method,
        )

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "threshold": float(self.threshold),
            "smooth_window": int(self.smooth_window),
            "min_len": int(self.min_len),
            "max_gap": int(self.max_gap),
            "smooth_method": self.smooth_method,
        }


__all__ = [
    "Interval",
    "PostprocessConfig",
    "alarm_rate_per_1000",
    "drop_short_events",
    "event_prf",
    "event_prf_overlap",
    "events_to_mask",
    "interval_iou",
    "mask_to_events",
    "match_events",
    "match_events_overlap",
    "merge_gaps",
    "postprocess_mask",
    "predicted_events",
    "smooth_scores",
    "threshold_mask",
]
