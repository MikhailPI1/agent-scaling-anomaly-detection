"""Тесты grouped runner: K агентов, бюджет и агрегация."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from agents.aggregator import MaxAggregator, MeanAggregator
from agents.budget import parameter_count_lstm_autoencoder
from agents.grouped_runner import GroupedRunner
from agents.selector import ChannelSelector
from agents.synthetic import generate_block_series


def _h1_like_split() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    data = generate_block_series(
        n_steps=900,
        n_channels=4,
        n_groups=2,
        seed=0,
        within_corr=0.8,
    )
    x = data["x"]

    x_train = x[:500].copy()
    x_validation = x[500:700].copy()
    x_test = x[700:900].copy()

    y_validation = np.zeros(len(x_validation), dtype=np.int8)
    y_test = np.zeros(len(x_test), dtype=np.int8)

    channel_std = x_train.std(axis=0)
    x_validation[80:90, 0] += 3.0 * channel_std[0]
    y_validation[80:90] = 1

    events = [
        {
            "type": "contextual",
            "start": 100,
            "stop": 110,
            "channels": [0],
        }
    ]
    x_test[100:110, 0] += 3.0 * channel_std[0]
    y_test[100:110] = 1

    return x_train, x_validation, y_validation, x_test, y_test, events, data


def test_grouped_runner_trains_k_agents_and_aggregates() -> None:
    x_train, x_validation, y_validation, x_test, y_test, events, _ = _h1_like_split()
    grouping = ChannelSelector().fit(x_train).select(2, strategy="corr_clusters")
    runner = GroupedRunner(
        window_size=10,
        latent_dim=2,
        epochs=2,
        batch_size=8,
        seed=0,
        target_parameters=5000,
        hidden_grid=(2, 4, 8, 16),
        allocation="equal",
        aggregator=MeanAggregator(),
    )
    result = runner.run(
        grouping,
        x_train,
        x_validation,
        y_validation,
        x_test,
        y_test,
        events_test=events,
    )

    assert result.n_agents == 2
    assert result.budget.total_parameters <= 5000
    assert not result.budget.over_budget
    assert result.agent_parameter_counts == result.budget.parameter_counts
    assert result.score_validation.shape == (200,)
    assert result.score_test.shape == (200,)
    assert result.contributions_validation.shape == (200, 4)
    assert result.contributions_test.shape == (200, 4)
    assert np.isfinite(result.threshold)
    assert result.agent_names == ("lstm_agent_0", "lstm_agent_1")
    assert result.test_per_type is not None
    assert "contextual" in result.test_per_type
    assert result.metadata["aggregator"] == "mean_aggregator"


def test_grouped_runner_fixed_budget_and_max_aggregator() -> None:
    x_train, x_validation, y_validation, x_test, y_test, events, _ = _h1_like_split()
    grouping = ChannelSelector().fit(x_train).select(2, strategy="corr_clusters")
    runner = GroupedRunner(
        window_size=10,
        hidden_dim=4,
        latent_dim=2,
        epochs=1,
        batch_size=8,
        seed=1,
        target_parameters=None,
        aggregator=MaxAggregator(),
    )
    result = runner.run(
        grouping,
        x_train,
        x_validation,
        y_validation,
        x_test,
        y_test,
        events_test=events,
    )

    expected = 2 * parameter_count_lstm_autoencoder(2, 4, 2)
    assert result.budget.allocation == "fixed"
    assert result.budget.total_parameters == expected
    assert result.agent_parameter_counts == (expected // 2, expected // 2)
    assert result.metadata["aggregator"] == "max_aggregator"


def test_grouped_runner_saves_arrays() -> None:
    x_train, x_validation, y_validation, x_test, y_test, events, _ = _h1_like_split()
    grouping = ChannelSelector().fit(x_train).select(2, strategy="corr_clusters")
    runner = GroupedRunner(
        window_size=10,
        hidden_dim=2,
        latent_dim=2,
        epochs=1,
        batch_size=8,
        seed=2,
        target_parameters=None,
    )
    result = runner.run(
        grouping,
        x_train,
        x_validation,
        y_validation,
        x_test,
        y_test,
        events_test=events,
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "run.npz"
        result.save_arrays(path)
        with np.load(path) as payload:
            assert np.allclose(
                payload["score_test"],
                result.score_test,
                equal_nan=True,
            )
            assert payload["agent_parameter_counts"].shape == (2,)


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
