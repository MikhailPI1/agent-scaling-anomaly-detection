"""Тесты офлайн-политик и границы R1."""

from __future__ import annotations

import math

import numpy as np

from experiments.article import analyze_channel_weighted as channel_weighted
from experiments.article import analyze_r1_boundary as boundary
from experiments.article import analyze_two_stage as two_stage
from experiments.article._common import weighted_agent_score
from evaluation.metrics import range_pr_auc


def _row(
    cell: str,
    seed: int,
    k: int,
    *,
    val: float,
    test: float,
) -> dict:
    return {
        "cell": cell,
        "seed": seed,
        "k": k,
        "strategy": "corr_clusters",
        "draw": 0,
        "validation": {"range_auprc": val},
        "test": {"range_auprc": test},
    }


def test_two_stage_policy_uses_validation_choice(monkeypatch) -> None:
    monkeypatch.setattr(two_stage, "train_x", lambda cell, seed: np.zeros((4, 4)))
    monkeypatch.setattr(
        two_stage,
        "silhouette_choice",
        lambda x, max_k=8: (2, {"2": 0.5}),
    )
    rows = [
        _row("c", 0, 1, val=0.10, test=0.10),
        _row("c", 0, 2, val=0.20, test=0.20),
        _row("c", 1, 1, val=0.10, test=0.10),
        _row("c", 1, 2, val=0.05, test=0.30),
    ]
    indexed = two_stage.index_rows(rows, "range_auprc")
    info = two_stage.analyze_cell(
        "c", indexed, "range_auprc", criterion="silhouette"
    )

    assert info["k_hat_counts"] == {"2": 2}
    assert info["split_fraction"] == 0.5
    assert math.isclose(info["mean_test_monolith"], 0.10)
    assert math.isclose(info["mean_test_split"], 0.25)
    assert math.isclose(info["mean_test_two_stage"], 0.15)
    assert math.isclose(info["two_stage_minus_monolith"]["delta"], 0.05)
    assert math.isclose(info["two_stage_minus_split"]["delta"], -0.10)


def test_channel_weighted_analyzer_uses_unequal_group_weights(
    tmp_path, monkeypatch
) -> None:
    y_test = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int8)
    agent_scores = np.array(
        [
            [0.1, 0.2, 0.9, 0.8, 0.1, 0.2, 0.9, 0.8, 0.1, 0.2, 0.9, 0.8],
            [0.2, 0.1, 0.8, 0.9, 0.2, 0.1, 0.8, 0.9, 0.2, 0.1, 0.8, 0.9],
        ]
    )
    score_file = tmp_path / "score.npz"
    np.savez_compressed(score_file, agent_scores_test=agent_scores)
    monkeypatch.setattr(channel_weighted, "score_path", lambda cell, row: score_file)
    monkeypatch.setattr(
        channel_weighted,
        "get_data",
        lambda cell, seed: {"test": {"y": y_test}},
    )
    row = {
        "cell": "e1b_kc4",
        "seed": 0,
        "k": 2,
        "strategy": "corr_clusters",
        "draw": 0,
        "grouping": {"groups": [[0, 1], [2, 3, 4, 5, 6, 7]]},
    }
    info = channel_weighted.analyze_cell([row], "e1b_kc4")
    assert info["n_used"] == 1
    assert info["q_by_k"]["2"]["groups_equal"] is False
    expected_equal = range_pr_auc(
        y_test, weighted_agent_score(agent_scores, np.array([0.5, 0.5]))
    )
    expected_channel = range_pr_auc(
        y_test, weighted_agent_score(agent_scores, np.array([0.25, 0.75]))
    )
    assert math.isclose(info["q_by_k"]["2"]["equal"], expected_equal)
    assert math.isclose(info["q_by_k"]["2"]["channel"], expected_channel)


def test_r1_boundary_compares_all_rho_and_q4_minus_q1() -> None:
    r1_rows = [
        _row("r1_e1b_rho040", 0, 1, val=0.0, test=0.10),
        _row("r1_e1b_rho040", 0, 4, val=0.0, test=0.06),
        _row("r1_e1b_rho040", 1, 1, val=0.0, test=0.12),
        _row("r1_e1b_rho040", 1, 4, val=0.0, test=0.08),
    ]
    main_rows = [
        _row("e1b_kc4", 0, 1, val=0.0, test=0.09),
        _row("e1b_kc4", 0, 4, val=0.0, test=0.14),
    ]
    payload = boundary.analyze(r1_rows, main_rows, "range_auprc", n_boot=200)
    cases = {item["rho"]: item for item in payload["cases"]}
    assert set(cases) == {0.05, 0.2, 0.4, 0.6, 0.7, 0.75, 0.8}
    assert math.isclose(cases[0.4]["q4_minus_q1"], -0.04)
    assert math.isclose(cases[0.8]["q4_minus_q1"], 0.05)
    assert cases[0.4]["n"] == 2
    assert cases[0.4]["ci95"][0] <= cases[0.4]["q4_minus_q1"] <= cases[0.4]["ci95"][1]
