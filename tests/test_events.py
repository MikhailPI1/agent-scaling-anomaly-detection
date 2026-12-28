"""Тесты событийной постобработки и метрик."""

from __future__ import annotations

import numpy as np

from evaluation.events import (
    alarm_rate_per_1000,
    drop_short_events,
    event_prf,
    event_prf_overlap,
    interval_iou,
    mask_to_events,
    match_events,
    merge_gaps,
    postprocess_mask,
    predicted_events,
    smooth_scores,
    threshold_mask,
)


def test_mask_to_events_roundtrip() -> None:
    mask = np.array([0, 1, 1, 0, 0, 1, 0], dtype=bool)
    events = mask_to_events(mask)
    assert events == [(1, 3), (5, 6)]


def test_drop_short_events() -> None:
    mask = np.array([0, 1, 0, 1, 1, 1, 0], dtype=bool)
    result = drop_short_events(mask, min_len=2)
    assert mask_to_events(result) == [(3, 6)]


def test_merge_gaps() -> None:
    mask = np.array([1, 1, 0, 0, 1, 1], dtype=bool)
    result = merge_gaps(mask, max_gap=2)
    assert mask_to_events(result) == [(0, 6)]


def test_smooth_preserves_nan() -> None:
    score = np.array([np.nan, 1.0, 1.0, 1.0, 1.0], dtype=float)
    smoothed = smooth_scores(score, window=3)
    assert np.isnan(smoothed[0])
    assert np.allclose(smoothed[1:], 1.0)


def test_postprocess_reduces_fragmentation() -> None:
    score = np.array([0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1], dtype=float)
    raw = threshold_mask(score, 0.5)
    assert len(mask_to_events(raw)) == 3

    events = predicted_events(score, 0.5, smooth_window=1, min_len=1, max_gap=1)
    assert len(events) == 1


def test_interval_iou() -> None:
    assert interval_iou((0, 10), (0, 10)) == 1.0
    assert abs(interval_iou((0, 10), (5, 15)) - 1 / 3) < 1e-9
    assert interval_iou((0, 5), (10, 15)) == 0.0


def test_match_events_one_to_one() -> None:
    predicted = [(0, 10), (2, 8)]
    true = [(1, 9)]
    matched = match_events(predicted, true, iou_threshold=0.5)
    assert len(matched) == 1
    assert matched[0][2] > 0.5


def test_event_prf_iou_and_overlap() -> None:
    predicted = [(0, 10), (20, 22)]
    true = [(0, 10), (30, 40)]
    strict = event_prf(predicted, true, iou_threshold=0.5)
    assert strict["n_matched"] == 1
    assert abs(strict["event_precision"] - 0.5) < 1e-9

    overlap = event_prf_overlap([(9, 11)], [(0, 10)])
    assert overlap["event_recall"] == 1.0
    assert overlap["event_precision"] == 1.0


def test_event_overlap_matching_is_order_invariant() -> None:
    true = [(0, 10), (7, 20)]
    predicted = [(6, 8), (1, 3)]

    forward = event_prf_overlap(predicted, true)
    backward = event_prf_overlap(list(reversed(predicted)), true)

    assert forward["n_matched"] == 2.0
    assert backward == forward
    assert forward["event_recall"] == 1.0
    assert forward["event_precision"] == 1.0


def test_event_prf_overlap_edge_cases() -> None:
    empty_true = event_prf_overlap([(0, 2)], [])
    assert empty_true["event_precision"] == 0.0
    assert empty_true["event_recall"] == 0.0
    assert empty_true["n_matched"] == 0.0

    empty_pred = event_prf_overlap([], [(0, 2)])
    assert empty_pred["n_pred_events"] == 0.0
    assert empty_pred["n_true_events"] == 1.0
    assert empty_pred["event_f1"] == 0.0


def test_alarm_rate() -> None:
    events = [(0, 2), (10, 12)]
    assert abs(alarm_rate_per_1000(events, 2000) - 1.0) < 1e-9


def test_postprocess_mask_order() -> None:
    score = np.zeros(20)
    score[2:4] = 1.0
    score[6:9] = 1.0
    mask = postprocess_mask(score, 0.5, smooth_window=1, min_len=2, max_gap=3)
    assert mask_to_events(mask) == [(2, 9)]


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
