"""Тесты range-based метрик статьи: range P/R, range PR-AUC, бюджет тревог, задержка."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from sklearn.metrics import f1_score

from evaluation.metrics import (
    detection_delay,
    event_f1,
    range_pr_auc,
    range_precision_recall,
    select_threshold,
    threshold_for_alarm_budget,
)


def test_range_precision_recall_partial_overlap() -> None:
    y_true = np.zeros(15, dtype=np.int8)
    y_true[2:5] = 1
    y_true[10:12] = 1
    score = np.zeros(15, dtype=float)
    score[2:5] = 1.0  # найдено только первое событие целиком

    metrics = range_precision_recall(y_true, score, threshold=0.5)

    assert metrics["range_precision"] == 1.0
    assert abs(metrics["range_recall"] - 3.0 / 5.0) < 1e-9
    assert metrics["n_true_events"] == 2.0
    assert metrics["n_pred_events"] == 1.0


def test_range_pr_auc_perfect_score() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    score = y_true.astype(float)

    assert range_pr_auc(y_true, score) > 0.99


def test_range_pr_auc_fragmentation_hurts() -> None:
    y_true = np.zeros(20, dtype=np.int8)
    y_true[2:8] = 1
    y_true[12:18] = 1

    dense = np.zeros(20, dtype=float)
    dense[2:8] = 1.0
    dense[12:18] = 1.0

    fragmented = np.zeros(20, dtype=float)
    fragmented[[2, 5, 12, 15]] = 1.0

    assert range_pr_auc(y_true, dense) > range_pr_auc(y_true, fragmented)


def test_range_pr_auc_is_overlap_not_iou_matching() -> None:
    """Одно длинное предсказание получает recall по доле перекрытых точек."""
    y_true = np.zeros(100, dtype=np.int8)
    y_true[10:15] = 1
    y_true[30:35] = 1
    y_true[60:65] = 1
    score = np.zeros(100, dtype=float)
    score[5:90] = 1.0

    metrics = range_precision_recall(y_true, score, threshold=0.5)
    assert abs(metrics["range_precision"] - 15.0 / 85.0) < 1e-9
    assert abs(metrics["range_recall"] - 1.0) < 1e-9


def test_range_pr_auc_equals_point_average_precision_on_full_grid() -> None:
    rng = np.random.default_rng(0)
    for _ in range(5):
        y_true = (rng.random(300) < 0.1).astype(np.int8)
        y_score = rng.random(300)
        assert abs(
            range_pr_auc(y_true, y_score, max_thresholds=len(y_true) + 1)
            - average_precision_score(y_true, y_score)
        ) < 1e-12


def test_range_precision_recall_matches_point_precision_recall() -> None:
    rng = np.random.default_rng(1)
    y_true = (rng.random(400) < 0.15).astype(np.int8)
    y_score = rng.random(400)
    threshold = float(np.quantile(y_score, 0.7))
    pred = y_score >= threshold
    true = y_true > 0
    overlap = float(np.sum(pred & true))
    expected_precision = overlap / max(float(pred.sum()), 1.0)
    expected_recall = overlap / max(float(true.sum()), 1.0)

    metrics = range_precision_recall(y_true, y_score, threshold)

    assert abs(metrics["range_precision"] - expected_precision) < 1e-12
    assert abs(metrics["range_recall"] - expected_recall) < 1e-12


def test_alarm_budget_respects_limit() -> None:
    score = np.zeros(1000, dtype=float)
    score[[100, 300, 700]] = 1.0  # три изолированные тревоги

    threshold, rate = threshold_for_alarm_budget(score, budget_per_1000=2.0)

    assert np.isfinite(threshold)
    assert rate <= 2.0


def test_alarm_budget_impossible_returns_inf() -> None:
    score = np.zeros(1000, dtype=float)
    score[[100, 300, 700]] = 1.0

    threshold, rate = threshold_for_alarm_budget(score, budget_per_1000=0.5)

    assert np.isinf(threshold)
    assert rate == 0.0


def test_select_threshold_tie_break_prefers_highest_threshold() -> None:
    y_true = np.array([0, 1, 0], dtype=np.int8)
    y_score = np.array([0.5, 0.4, 0.1], dtype=float)

    threshold, best_f1 = select_threshold(y_true, y_score)

    # Порог 0.1 и 0.4 дают одинаковый максимальный F1 = 2/3; выбираем 0.4.
    assert threshold == 0.4
    assert abs(best_f1 - 2.0 / 3.0) < 1e-12
    assert abs(
        best_f1 - f1_score(y_true, (y_score >= threshold).astype(np.int8))
    ) < 1e-12


def test_select_threshold_matches_sklearn_f1() -> None:
    rng = np.random.default_rng(11)
    for _ in range(20):
        y_true = (rng.random(40) < 0.25).astype(np.int8)
        y_score = rng.integers(0, 6, size=40).astype(float)
        if y_true.sum() == 0:
            y_true[0] = 1
        threshold, best_f1 = select_threshold(y_true, y_score)
        best_expected = max(
            f1_score(
                y_true,
                (y_score >= float(candidate)).astype(np.int8),
                zero_division=0,
            )
            for candidate in np.unique(y_score)
        )
        assert abs(best_f1 - best_expected) < 1e-12
        assert abs(
            best_f1
            - f1_score(y_true, (y_score >= threshold).astype(np.int8), zero_division=0)
        ) < 1e-12


def test_select_threshold_edge_cases() -> None:
    threshold, f1 = select_threshold(
        np.zeros(5, dtype=np.int8), np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    )
    assert threshold == 0.5
    assert f1 == 0.0

    nan_threshold, nan_f1 = select_threshold(
        np.array([1, 0], dtype=np.int8), np.array([np.nan, np.nan])
    )
    assert np.isnan(nan_threshold)
    assert np.isnan(nan_f1)

    # NaN-точки отбрасываются, порог выбирается по оставшимся score.
    threshold, f1 = select_threshold(
        np.array([1, 0, 1], dtype=np.int8),
        np.array([0.9, 0.1, np.nan]),
    )
    assert threshold == 0.9
    assert abs(f1 - 1.0) < 1e-12


def test_alarm_budget_preserves_time_axis_with_nan() -> None:
    score = np.array([1.0, 1.0, np.nan, 1.0, 1.0])

    threshold, rate = threshold_for_alarm_budget(score, budget_per_1000=400.0)

    # NaN разрывает интервалы: две тревоги на 5 точках = 400 на 1000.
    assert threshold == 1.0
    assert abs(rate - 400.0) < 1e-12


def test_alarm_budget_all_nan_and_zero_budget() -> None:
    threshold, rate = threshold_for_alarm_budget(
        np.array([np.nan, np.nan]), budget_per_1000=10.0
    )
    assert np.isnan(threshold)
    assert np.isnan(rate)

    threshold, rate = threshold_for_alarm_budget(
        np.array([0.1, 0.9, 0.1]), budget_per_1000=0.0
    )
    assert np.isinf(threshold)
    assert rate == 0.0


def test_event_f1_uses_shared_overlap_semantics() -> None:
    y_true = np.zeros(30, dtype=np.int8)
    y_true[0:6] = 1
    y_true[8:16] = 1
    y_score = np.zeros(30, dtype=float)
    y_score[5:9] = 1.0  # пересекает оба истинных события
    y_score[1:3] = 1.0  # пересекает только первое

    metrics = event_f1(y_true, y_score, threshold=0.5)

    assert metrics["n_true_events"] == 2.0
    assert metrics["n_pred_events"] == 2.0
    assert metrics["event_recall"] == 1.0
    assert "n_matched" not in metrics


def test_detection_delay_counts_offset() -> None:
    y_true = np.zeros(10, dtype=np.int8)
    y_true[2:7] = 1
    score = np.zeros(10, dtype=float)
    score[4] = 1.0

    result = detection_delay(y_true, score, threshold=0.5)

    assert result["n_matched"] == 1.0
    assert result["delay_median"] == 2.0
