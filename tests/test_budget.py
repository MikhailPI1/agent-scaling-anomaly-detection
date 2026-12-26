"""Тесты бюджета параметров для grouped runner."""

from __future__ import annotations

import numpy as np

from agents.budget import (
    BudgetMatcher,
    choose_hidden_dim,
    parameter_count_lstm_autoencoder,
)
from agents.lstm_agent import LSTMAgent


def test_parameter_formula_matches_actual_model() -> None:
    cases = [
        (2, 4, 2, 1),
        (8, 8, 4, 1),
        (4, 8, 4, 2),
    ]
    for input_dim, hidden_dim, latent_dim, num_layers in cases:
        expected = parameter_count_lstm_autoencoder(
            input_dim,
            hidden_dim,
            latent_dim,
            num_layers,
        )
        agent = LSTMAgent(
            n_channels=input_dim,
            window_size=10,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            seed=0,
        )
        assert agent.parameter_count() == expected, (
            input_dim,
            hidden_dim,
            latent_dim,
            num_layers,
            agent.parameter_count(),
            expected,
        )


def test_equal_allocation_fits_budget() -> None:
    matcher = BudgetMatcher(
        hidden_grid=(2, 4, 8, 16),
        latent_dim=4,
        allocation="equal",
    )
    plan = matcher.plan([2, 2, 2, 2], target_parameters=5000)

    assert plan.n_agents == 4
    assert plan.total_parameters <= 5000
    assert not plan.over_budget
    assert plan.allocation == "equal"
    assert all(count <= 5000 / 4 for count in plan.parameter_counts)


def test_proportional_allocation_fits_budget() -> None:
    matcher = BudgetMatcher(
        hidden_grid=(2, 4, 8, 16),
        latent_dim=4,
        allocation="proportional",
    )
    plan = matcher.plan([1, 1, 3, 3], target_parameters=8000)

    assert plan.n_agents == 4
    assert plan.total_parameters <= 8000
    assert not plan.over_budget
    assert plan.allocation == "proportional"
    assert plan.n_channels_per_agent == (1, 1, 3, 3)


def test_fixed_plan() -> None:
    plan = BudgetMatcher(latent_dim=4).plan_fixed([2, 2], hidden_dim=4)
    assert plan.hidden_dims == (4, 4)
    assert plan.allocation == "fixed"
    assert plan.target_parameters is None
    assert plan.total_parameters == 2 * parameter_count_lstm_autoencoder(2, 4, 4)


def test_over_budget_is_reported() -> None:
    plan = BudgetMatcher(hidden_grid=(2, 4), latent_dim=4).plan(
        [2, 2],
        target_parameters=1,
    )
    assert plan.over_budget
    assert plan.total_parameters > 1


def test_choose_hidden_dim_uses_max_feasible() -> None:
    hidden = choose_hidden_dim(
        input_dim=2,
        budget=500,
        hidden_grid=(2, 4, 8),
        latent_dim=4,
    )
    assert hidden == 4  # h=8 уже не влезает в 500


def test_plan_to_dict() -> None:
    plan = BudgetMatcher(hidden_grid=(2, 4), latent_dim=2).plan_fixed(
        [2, 2],
        hidden_dim=2,
    )
    payload = plan.to_dict()
    assert payload["hidden_dims"] == [2, 2]
    assert payload["n_channels_per_agent"] == [2, 2]
    assert payload["allocation"] == "fixed"
    assert np.isfinite(payload["total_parameters"])


def _run_all() -> None:
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            value()
            print(f"OK {name}")


if __name__ == "__main__":
    _run_all()
