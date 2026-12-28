r"""Подбор бюджета параметров для \(K\) локальных LSTM-агентов.

Математическая база — точное число параметров текущего
`LSTMAutoencoder`:

- encoder LSTM: \(4h(D_0+h+2) + (L-1)4h(2h+2)\);
- decoder LSTM: \(L\cdot4h(2h+2)\);
- latent: \(2h z + z + h\);
- output: \(hD_0 + D_0\),

где \(D_0\) — число каналов группы, \(h\) — hidden_dim, \(z\) — latent_dim,
\(L\) — число слоёв.

`BudgetMatcher` распределяет суммарный бюджет \(B\) между агентами
(`equal` или `proportional`) и выбирает максимальный `hidden_dim` из
сетки так, чтобы сумма параметров не превышала \(B\).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

Allocation = Literal["equal", "proportional", "fixed"]

DEFAULT_HIDDEN_GRID: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    12,
    16,
    24,
    32,
    48,
    64,
    96,
    128,
)


def parameter_count_lstm_autoencoder(
    input_dim: int,
    hidden_dim: int,
    latent_dim: int,
    num_layers: int = 1,
) -> int:
    """RU: Точное число параметров `LSTMAutoencoder` для текущей реализации."""

    if input_dim < 1 or hidden_dim < 1 or latent_dim < 1:
        raise ValueError("input_dim, hidden_dim, latent_dim должны быть > 0")
    if num_layers < 1:
        raise ValueError("num_layers должен быть >= 1")

    h = int(hidden_dim)
    d = int(input_dim)
    z = int(latent_dim)
    layers = int(num_layers)

    encoder = 4 * h * (d + h + 2) + (layers - 1) * 4 * h * (2 * h + 2)
    decoder = layers * 4 * h * (2 * h + 2)
    latent = 2 * h * z + z + h
    output = h * d + d
    return int(encoder + decoder + latent + output)


def choose_hidden_dim(
    input_dim: int,
    budget: float,
    hidden_grid: Sequence[int],
    latent_dim: int,
    num_layers: int = 1,
) -> int:
    """RU: Максимальный hidden_dim из сетки, влезающий в бюджет агента."""

    grid = sorted({int(value) for value in hidden_grid if int(value) > 0})
    if not grid:
        raise ValueError("hidden_grid пуст")
    best = grid[0]
    for hidden in grid:
        count = parameter_count_lstm_autoencoder(
            input_dim,
            hidden,
            latent_dim,
            num_layers,
        )
        if count <= budget:
            best = hidden
    return best


@dataclass(frozen=True)
class BudgetPlan:
    """RU: План распределения параметров по агентам."""

    hidden_dims: tuple[int, ...]
    latent_dim: int
    num_layers: int
    n_channels_per_agent: tuple[int, ...]
    parameter_counts: tuple[int, ...]
    target_parameters: int | None
    allocation: str
    over_budget: bool
    total_parameters: int

    @property
    def n_agents(self) -> int:
        return len(self.hidden_dims)

    @property
    def slack(self) -> int | None:
        if self.target_parameters is None:
            return None
        return self.target_parameters - self.total_parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "hidden_dims": list(self.hidden_dims),
            "latent_dim": self.latent_dim,
            "num_layers": self.num_layers,
            "n_channels_per_agent": list(self.n_channels_per_agent),
            "parameter_counts": list(self.parameter_counts),
            "target_parameters": self.target_parameters,
            "allocation": self.allocation,
            "over_budget": self.over_budget,
            "total_parameters": self.total_parameters,
            "slack": self.slack,
        }


class BudgetMatcher:
    r"""RU: Распределяет \(B\) между \(K\) агентами и подбирает hidden_dim."""

    def __init__(
        self,
        hidden_grid: Sequence[int] | None = None,
        latent_dim: int = 32,
        num_layers: int = 1,
        allocation: Allocation = "equal",
    ) -> None:
        if latent_dim < 1:
            raise ValueError("latent_dim должен быть > 0")
        if num_layers < 1:
            raise ValueError("num_layers должен быть >= 1")
        if allocation not in ("equal", "proportional", "fixed"):
            raise ValueError(f"Неизвестное allocation: {allocation!r}")
        self.hidden_grid = tuple(
            sorted({int(value) for value in (hidden_grid or DEFAULT_HIDDEN_GRID)})
        )
        if not self.hidden_grid or any(value < 1 for value in self.hidden_grid):
            raise ValueError("hidden_grid должен содержать положительные значения")
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)
        self.allocation = allocation

    def plan(
        self,
        n_channels_per_agent: Sequence[int],
        target_parameters: int,
    ) -> BudgetPlan:
        """RU: Подбирает hidden_dim для каждой группы под общий бюджет B."""

        channels = tuple(int(value) for value in n_channels_per_agent)
        if not channels:
            raise ValueError("Нужен хотя бы один агент")
        if any(value < 1 for value in channels):
            raise ValueError("Число каналов у агента должно быть > 0")
        target = int(target_parameters)
        if target <= 0:
            raise ValueError("target_parameters должен быть > 0")

        if self.allocation == "equal":
            budgets = [target / len(channels)] * len(channels)
        elif self.allocation == "proportional":
            total_channels = sum(channels)
            budgets = [target * value / total_channels for value in channels]
        else:
            raise ValueError("plan() не поддерживает allocation='fixed'")

        hidden_dims: list[int] = []
        counts: list[int] = []
        over_budget = False
        for n_channels, budget in zip(channels, budgets):
            hidden = choose_hidden_dim(
                n_channels,
                budget,
                self.hidden_grid,
                self.latent_dim,
                self.num_layers,
            )
            count = parameter_count_lstm_autoencoder(
                n_channels,
                hidden,
                self.latent_dim,
                self.num_layers,
            )
            if count > budget:
                over_budget = True
            hidden_dims.append(hidden)
            counts.append(count)

        total = int(sum(counts))
        if total > target:
            over_budget = True
        return BudgetPlan(
            hidden_dims=tuple(hidden_dims),
            latent_dim=self.latent_dim,
            num_layers=self.num_layers,
            n_channels_per_agent=channels,
            parameter_counts=tuple(counts),
            target_parameters=target,
            allocation=self.allocation,
            over_budget=over_budget,
            total_parameters=total,
        )

    def plan_fixed(
        self,
        n_channels_per_agent: Sequence[int],
        hidden_dim: int,
    ) -> BudgetPlan:
        """RU: Фиксированный hidden_dim для всех агентов (без budget matching)."""

        channels = tuple(int(value) for value in n_channels_per_agent)
        if not channels:
            raise ValueError("Нужен хотя бы один агент")
        if hidden_dim < 1:
            raise ValueError("hidden_dim должен быть > 0")
        counts = tuple(
            parameter_count_lstm_autoencoder(
                n_channels,
                hidden_dim,
                self.latent_dim,
                self.num_layers,
            )
            for n_channels in channels
        )
        return BudgetPlan(
            hidden_dims=(int(hidden_dim),) * len(channels),
            latent_dim=self.latent_dim,
            num_layers=self.num_layers,
            n_channels_per_agent=channels,
            parameter_counts=counts,
            target_parameters=None,
            allocation="fixed",
            over_budget=False,
            total_parameters=int(sum(counts)),
        )


__all__ = [
    "Allocation",
    "BudgetMatcher",
    "BudgetPlan",
    "DEFAULT_HIDDEN_GRID",
    "choose_hidden_dim",
    "parameter_count_lstm_autoencoder",
]
