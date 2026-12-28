"""Тесты анализа статьи: bootstrap-ДИ средних разностей по зёрнам."""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.stats import bootstrap_ci
from experiments.article.analyze_article import paired_tests


def _rows(deltas: list[float], cell: str = "cell") -> list[dict]:
    rows: list[dict] = []
    for seed, delta in enumerate(deltas):
        rows.append(
            {
                "cell": cell,
                "seed": seed,
                "k": 1,
                "strategy": "corr_clusters",
                "test": {"range_auprc": 0.5},
            }
        )
        rows.append(
            {
                "cell": cell,
                "seed": seed,
                "k": 2,
                "strategy": "corr_clusters",
                "test": {"range_auprc": 0.5 + delta},
            }
        )
    return rows


def test_paired_tests_ci_is_bootstrap_of_mean_not_raw_quantiles() -> None:
    deltas = [0.05, -0.03, 0.04, 0.02, -0.01, 0.06, 0.03, 0.01, 0.04, 0.02]
    result = paired_tests(_rows(deltas), "range_auprc", "cell", 1, [1, 2])
    test = result["tests"][0]

    expected_low, expected_high = bootstrap_ci(
        np.asarray(deltas), n_boot=2000, seed=101 + 2
    )
    assert test["ci95"][0] == pytest.approx(expected_low, abs=1e-12)
    assert test["ci95"][1] == pytest.approx(expected_high, abs=1e-12)
    assert test["ci_method"] == "percentile_bootstrap_of_mean_over_seeds"
    assert test["mean_difference"] == pytest.approx(float(np.mean(deltas)), abs=1e-12)

    # Для среднего ДИ заметно уже размаха самих разностей (старая ошибка
    # возвращала процентили исходных разностей).
    raw_low, raw_high = np.percentile(deltas, [2.5, 97.5])
    assert (test["ci95"][0] > raw_low) and (test["ci95"][1] < raw_high)
    assert test["ci95"][0] <= test["mean_difference"] <= test["ci95"][1]
    assert 0.0 <= test["p_bh"] <= 1.0
