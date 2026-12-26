"""Проверки конфигураций Stage A (R5, R3, R2)."""

from __future__ import annotations

from pathlib import Path

import pytest

from agents.budget import BudgetMatcher
from experiments.common import load_config, resolve_hidden_grid

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "configs" / "experiments"


def _config(name: str) -> dict:
    return load_config(EXP / name)


def test_r5_full_grid_k1_to_16_fits_budget() -> None:
    config = _config("r5_e1c_k16.yaml")
    assert config["cell"] == "r5_e1c_k16"
    assert config["k_grid"] == list(range(1, 17))
    matcher = BudgetMatcher(
        hidden_grid=resolve_hidden_grid(config),
        latent_dim=config["latent_dim"],
        num_layers=config["num_layers"],
        allocation=config["allocation"],
    )
    plan = matcher.plan([1] * 16, config["target_parameters"])
    assert not plan.over_budget
    assert plan.total_parameters <= config["target_parameters"]


@pytest.mark.parametrize(
    ("name", "sizes"),
    [
        ("r3_e3a_prop.yaml", [1, 1, 3, 3]),
        ("r3_e3b_prop.yaml", [1, 2, 2, 3]),
    ],
)
def test_r3_proportional_configs_fit_budget(name: str, sizes: list[int]) -> None:
    config = _config(name)
    assert config["allocation"] == "proportional"
    assert config["group_sizes"] == sizes
    assert config["k_grid"] == list(range(1, 9))
    matcher = BudgetMatcher(
        hidden_grid=resolve_hidden_grid(config),
        latent_dim=config["latent_dim"],
        num_layers=config["num_layers"],
        allocation="proportional",
    )
    plan = matcher.plan(sizes, config["target_parameters"])
    assert not plan.over_budget
    per_channel = [
        count / size
        for count, size in zip(plan.parameter_counts, sizes)
    ]
    # proportional должен выравнивать параметры на канал, а не бюджет на группу
    assert max(per_channel) / min(per_channel) < 1.05


@pytest.mark.parametrize(
    ("name", "kc", "channels"),
    [
        ("r2_e1a_random.yaml", 2, 8),
        ("r2_e1b_random.yaml", 4, 8),
        ("r2_e1c_random.yaml", 8, 16),
        ("r2_e3a_random.yaml", 4, 8),
        ("r2_e3b_random.yaml", 4, 8),
    ],
)
def test_r2_random_configs(name: str, kc: int, channels: int) -> None:
    config = _config(name)
    assert config["n_channels"] == channels
    assert config["k_grid"] == [kc]
    assert config["n_random_draws"] >= 5
    assert config["random_strategy"] == "random_groups_sized"
    assert config["include_oracle"] is True
    assert config["allocation"] == "equal"
