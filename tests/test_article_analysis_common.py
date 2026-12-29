"""Регрессионные тесты общих хелперов offline-анализа статьи (M1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.metrics import range_pr_auc
from evaluation.stats import paired_effect_size_dz, tost_paired
from experiments.article import analyze_stage_a, analyze_stage_b
from experiments.article._common import (
    load_rows,
    masked_type_ap,
    mean_std,
    paired_difference_stats,
    weighted_agent_score,
)

ROOT = Path(__file__).resolve().parents[1]


def test_load_rows_supports_results_cells_and_missing(tmp_path: Path) -> None:
    flat = tmp_path / "flat.json"
    flat.write_text(
        json.dumps({"results": [{"a": 1}, {"a": 2}]}), encoding="utf-8"
    )
    nested = tmp_path / "nested.json"
    nested.write_text(
        json.dumps({"cells": [{"results": [{"b": 3}]}, {"results": [{"b": 4}]}]}),
        encoding="utf-8",
    )

    assert load_rows(flat) == [{"a": 1}, {"a": 2}]
    assert load_rows(nested) == [{"b": 3}, {"b": 4}]
    assert load_rows(tmp_path / "missing.json", missing_ok=True) == []


def test_weighted_agent_score_matches_equal_and_channel_weights() -> None:
    scores = np.array(
        [
            [1.0, 2.0, np.nan, 4.0, np.nan],
            [3.0, 2.0, 6.0, 8.0, np.nan],
        ]
    )
    equal = weighted_agent_score(scores, np.array([0.5, 0.5]))
    assert np.allclose(equal[:2], [2.0, 2.0])
    assert equal[2] == 6.0
    assert np.isnan(equal[4])
    assert np.allclose(equal[3], 6.0)

    weighted = weighted_agent_score(scores, np.array([0.25, 0.75]))
    assert np.allclose(weighted[:2], [2.5, 2.0])
    assert weighted[2] == 6.0
    assert np.isnan(weighted[4])
    assert np.allclose(weighted[3], 7.0)

    # NaN одного агента не должен обнулять второй: веса ренормируются.
    weighted_nan = weighted_agent_score(
        np.array([[np.nan, 10.0], [4.0, np.nan]]),
        np.array([0.8, 0.2]),
    )
    assert np.allclose(weighted_nan, [4.0, 10.0])


def test_paired_difference_stats_contract() -> None:
    left = [1.0, 2.0, 4.0, float("nan")]
    right = [0.0, 2.0, 1.0, 1.0]

    stats = paired_difference_stats(
        left, right, n_boot=500, seed=7, atol=1e-15
    )

    assert stats["n"] == 3
    assert abs(stats["delta"] - 4.0 / 3.0) < 1e-12
    assert stats["ci95"][0] <= stats["ci95"][1]
    assert 0.0 <= stats["p"] <= 1.0

    zero = paired_difference_stats([1.0, 2.0], [1.0, 2.0], n_boot=100, seed=0)
    assert zero["p"] == 1.0
    assert zero["delta"] == 0.0

    empty = paired_difference_stats([], [], n_boot=100, seed=0)
    assert empty["n"] == 0
    assert np.isnan(empty["delta"])


def test_mean_std_matches_numpy_contract() -> None:
    mean, std = mean_std([1.0, 2.0, 3.0, float("nan")])
    assert abs(mean - 2.0) < 1e-12
    assert abs(std - 1.0) < 1e-12
    assert np.isnan(mean_std([])[0])


def test_legacy_statistics_helpers_match_canonical() -> None:
    x = np.array([0.1, 0.2, 0.35, 0.5, 0.6])
    y = np.array([0.0, 0.1, 0.2, 0.4, 0.7])

    assert abs(paired_effect_size_dz(x, y) - np.mean(x - y) / np.std(x - y, ddof=1)) < 1e-12
    tost = tost_paired(x, y, margin=0.2)
    assert tost["df"] == 4
    assert 0.0 <= tost["tost_p"] <= 1.0
    assert "tost_equivalent" in tost


def test_bh_adjust_matches_stage_a_and_handles_nan() -> None:
    raw = [0.01, 0.04, 0.03, float("nan"), 0.2]
    adjusted = analyze_stage_a.bh_adjust(raw)

    assert np.isnan(adjusted[3])
    # Для конечных p-values BH монотонен и не меньше исходного p.
    finite = adjusted[[0, 1, 2, 4]]
    assert np.all(finite >= np.array([0.01, 0.04, 0.03, 0.2]) - 1e-12)
    assert np.all(finite <= 1.0)
    assert abs(adjusted[0] - 0.04) < 1e-12


def test_stage_b_uses_canonical_metrics() -> None:
    rng = np.random.default_rng(3)
    for _ in range(10):
        y_true = (rng.random(200) < 0.2).astype(np.int8)
        y_score = rng.random(200)
        assert abs(
            analyze_stage_b.range_pr_auc(y_true, y_score)
            - range_pr_auc(y_true, y_score)
        ) < 1e-15
    assert analyze_stage_b.select_threshold is not None


def test_masked_type_ap_masks_other_event_types() -> None:
    events = [
        {"type": "point", "start": 10, "stop": 12},
        {"type": "collective", "start": 40, "stop": 44},
    ]
    score = np.zeros(60, dtype=float)
    score[10:12] = 0.9
    score[40:44] = 1.0
    score[0] = 0.95  # нормальная точка: шум

    point_ap = masked_type_ap(score, events, "point")
    collective_ap = masked_type_ap(score, events, "collective")

    assert np.isfinite(point_ap)
    assert np.isfinite(collective_ap)
    # При идеальном разделении внутри выбранных точек AP близко к 1.
    assert collective_ap > 0.9


def test_saved_metrics_rows_load_and_pair_on_real_results() -> None:
    path = ROOT / "results" / "article" / "metrics_all.json"
    if not path.exists():
        return
    rows = load_rows(path)
    assert len(rows) == 560
    cell_rows = [
        r
        for r in rows
        if r.get("cell") == "e1c_kc8"
        and r.get("strategy", "corr_clusters") == "corr_clusters"
    ]
    by_k: dict[int, dict[int, float]] = {}
    for row in cell_rows:
        value = row.get("test", {}).get("range_auprc")
        if value is None or not np.isfinite(value):
            continue
        by_k.setdefault(int(row["k"]), {})[int(row["seed"])] = float(value)
    seeds = sorted(set(by_k[8]) & set(by_k[16]) if 16 in by_k else set(by_k[8]))
    assert seeds
    if 16 in by_k:
        left = [by_k[16][s] for s in seeds]
        right = [by_k[8][s] for s in seeds]
        stats = paired_difference_stats(
            left, right, n_boot=200, seed=17, atol=1e-15
        )
        assert stats["n"] == len(seeds)
