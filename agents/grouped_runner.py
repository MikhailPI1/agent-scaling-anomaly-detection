r"""Grouped runner: \(K\) локальных LSTM-агентов + aggregator.

Поток:

```text
Grouping --> BudgetMatcher --> K LSTMAgent --> score_series
                                             |
                                             v
                                  Aggregator (mean/max)
                                             |
                                             v
                                  threshold --> events/metrics
```

Runner не меняет контракт локального агента: каждый агент обучается на
своей группе каналов, а его `score_series` даёт свидетельство на каждую
точку времени. Агрегатор получает локальные вклады и собирает глобальный
поканальный вектор через `channel_groups`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agents.aggregator import (
    Aggregator,
    MaxAggregator,
    MeanAggregator,
    aggregate_fast_arrays,
    aggregate_timestep_arrays,
)
from agents.budget import BudgetMatcher, BudgetPlan
from agents.selector import Grouping
from evaluation.metrics import per_type_metrics, select_threshold, summarize


@dataclass(frozen=True)
class FittedAgents:
    """RU: Обученные агенты и план бюджета для одной группировки."""

    groups: tuple[tuple[int, ...], ...]
    plan: BudgetPlan
    agents: tuple[Any, ...]
    agent_names: tuple[str, ...]
    parameter_counts: tuple[int, ...]


@dataclass(frozen=True)
class ScoredSplit:
    """RU: Агрегированный score и вклады одного split'а."""

    score: np.ndarray
    contributions: np.ndarray | None
    agent_scores: np.ndarray


@dataclass(frozen=True)
class EvaluationResult:
    """RU: Порог и метрики, посчитанные по готовым score."""

    threshold: float
    validation_f1: float
    validation: dict[str, float]
    test: dict[str, float]
    test_per_type: dict[str, dict[str, float]] | None


@dataclass(frozen=True)
class GroupedRunResult:
    """RU: Результат одного grouped-прогона."""

    grouping: Grouping
    budget: BudgetPlan
    threshold: float
    validation_f1: float
    validation: dict[str, float]
    test: dict[str, float]
    test_per_type: dict[str, dict[str, float]] | None
    agent_names: tuple[str, ...]
    agent_parameter_counts: tuple[int, ...]
    score_validation: np.ndarray
    score_test: np.ndarray
    contributions_validation: np.ndarray | None
    contributions_test: np.ndarray | None
    agent_scores_validation: np.ndarray | None = None
    agent_scores_test: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_agents(self) -> int:
        return len(self.agent_names)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "grouping": self.grouping.to_dict(),
            "budget": self.budget.to_dict(),
            "threshold": self.threshold,
            "validation_f1": self.validation_f1,
            "validation": dict(self.validation),
            "test": dict(self.test),
            "test_per_type": self.test_per_type,
            "agent_names": list(self.agent_names),
            "agent_parameter_counts": list(self.agent_parameter_counts),
            "metadata": dict(self.metadata),
        }

    def save_arrays(self, path: str | Path) -> None:
        payload = {
            "score_validation": np.asarray(self.score_validation, dtype=np.float32),
            "score_test": np.asarray(self.score_test, dtype=np.float32),
            "agent_parameter_counts": np.asarray(self.agent_parameter_counts),
        }
        if self.contributions_validation is not None:
            payload["contributions_validation"] = np.asarray(
                self.contributions_validation, dtype=np.float32
            )
        if self.contributions_test is not None:
            payload["contributions_test"] = np.asarray(
                self.contributions_test, dtype=np.float32
            )
        if self.agent_scores_validation is not None:
            payload["agent_scores_validation"] = np.asarray(
                self.agent_scores_validation, dtype=np.float32
            )
        if self.agent_scores_test is not None:
            payload["agent_scores_test"] = np.asarray(
                self.agent_scores_test, dtype=np.float32
            )
        np.savez_compressed(path, **payload)


class GroupedRunner:
    """RU: Обучает K агентов на группах и агрегирует их свидетельства."""

    name = "grouped_runner"
    version = "0.1.0"

    def __init__(
        self,
        window_size: int,
        *,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        num_layers: int = 1,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 1e-3,
        score_aggregation: str = "mean",
        aggregator: Aggregator | None = None,
        seed: int = 0,
        target_parameters: int | None = None,
        hidden_grid: Sequence[int] | None = None,
        allocation: str = "equal",
    ) -> None:
        if window_size < 2:
            raise ValueError("window_size должен быть >= 2")
        if score_aggregation not in ("mean", "max"):
            raise ValueError("score_aggregation должен быть 'mean' или 'max'")
        if target_parameters is not None and target_parameters <= 0:
            raise ValueError("target_parameters должен быть > 0")

        self.window_size = int(window_size)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.num_layers = int(num_layers)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.score_aggregation = str(score_aggregation)
        self.aggregator = aggregator or MeanAggregator()
        self.seed = int(seed)
        self.target_parameters = (
            int(target_parameters) if target_parameters is not None else None
        )
        self.budget_matcher = BudgetMatcher(
            hidden_grid=hidden_grid,
            latent_dim=self.latent_dim,
            num_layers=self.num_layers,
            allocation=allocation,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "runner": self.name,
            "version": self.version,
            "window_size": self.window_size,
            "hidden_dim": self.hidden_dim,
            "latent_dim": self.latent_dim,
            "epochs": self.epochs,
            "aggregator": self.aggregator.name,
            "target_parameters": self.target_parameters,
        }

    def healthcheck(self) -> dict[str, Any]:
        return {
            "runner": self.name,
            "version": self.version,
            "status": "ok",
            "aggregator": self.aggregator.name,
        }

    def _aggregate(
        self,
        score_dicts: Sequence[dict[str, np.ndarray]],
        groups: Sequence[Sequence[int]],
        n_channels: int,
        agent_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """RU: Агрегирует локальные score/вклады по времени.

        Для стандартных mean/max используется векторизованный путь; кастомный
        агрегатор идёт через построчный цикл с контрактом `AgentResponse`.
        """

        if isinstance(self.aggregator, (MeanAggregator, MaxAggregator)):
            return self._aggregate_fast(score_dicts, groups, n_channels)
        return self._aggregate_by_timestep(
            score_dicts,
            groups,
            n_channels,
            agent_names,
        )

    def _aggregate_fast(
        self,
        score_dicts: Sequence[dict[str, np.ndarray]],
        groups: Sequence[Sequence[int]],
        n_channels: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """RU: Векторизованная mean/max агрегация непересекающихся групп."""

        return aggregate_fast_arrays(
            self.aggregator, score_dicts, groups, n_channels
        )

    def _aggregate_by_timestep(
        self,
        score_dicts: Sequence[dict[str, np.ndarray]],
        groups: Sequence[Sequence[int]],
        n_channels: int,
        agent_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """RU: Построчная агрегация через `Aggregator` (кастомные стратегии)."""

        return aggregate_timestep_arrays(
            self.aggregator,
            score_dicts,
            groups,
            n_channels,
            agent_names,
        )

    def _validate_x(
        self,
        x: np.ndarray,
        grouping: Grouping,
        *,
        name: str,
        n_channels: int | None = None,
    ) -> tuple[np.ndarray, int]:
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f"{name} должен быть двумерным")
        actual_channels = int(values.shape[1])
        if n_channels is None:
            if grouping.n_channels != actual_channels:
                raise ValueError(
                    "grouping.n_channels не совпадает с числом каналов"
                )
            if grouping.channel_indices != tuple(range(actual_channels)):
                raise ValueError(
                    "Grouping должен покрывать все каналы ровно один раз"
                )
            n_channels = actual_channels
        elif actual_channels != n_channels:
            raise ValueError("Число каналов в split'ах не совпадает")
        return values, n_channels

    def fit_agents(
        self,
        grouping: Grouping,
        x_train: np.ndarray,
    ) -> FittedAgents:
        """RU: Планирует бюджет и обучает K агентов на группах каналов."""

        from agents.lstm_agent import LSTMAgent

        x_train, n_channels = self._validate_x(
            x_train, grouping, name="x_train"
        )
        groups = tuple(tuple(group) for group in grouping.groups)
        channel_counts = [len(group) for group in groups]
        if self.target_parameters is not None:
            plan = self.budget_matcher.plan(channel_counts, self.target_parameters)
            if plan.over_budget:
                raise ValueError(
                    "BudgetMatcher не смог уложиться в target_parameters: "
                    f"{plan.total_parameters} > {plan.target_parameters}"
                )
        else:
            plan = self.budget_matcher.plan_fixed(channel_counts, self.hidden_dim)

        agents: list[Any] = []
        agent_names: list[str] = []
        parameter_counts: list[int] = []
        for agent_index, group in enumerate(groups):
            agent = LSTMAgent(
                n_channels=len(group),
                window_size=self.window_size,
                hidden_dim=plan.hidden_dims[agent_index],
                latent_dim=plan.latent_dim,
                num_layers=plan.num_layers,
                lr=self.lr,
                seed=self.seed + agent_index,
                score_aggregation=self.score_aggregation,
            )
            agent.name = f"lstm_agent_{agent_index}"
            agent.fit(
                x_train[:, list(group)],
                epochs=self.epochs,
                batch_size=self.batch_size,
            )
            agents.append(agent)
            agent_names.append(agent.name)
            parameter_counts.append(agent.parameter_count())

        if tuple(parameter_counts) != plan.parameter_counts:
            raise RuntimeError(
                "parameter_count() не совпал с BudgetPlan: "
                f"{parameter_counts} != {plan.parameter_counts}"
            )
        return FittedAgents(
            groups=groups,
            plan=plan,
            agents=tuple(agents),
            agent_names=tuple(agent_names),
            parameter_counts=tuple(parameter_counts),
        )

    def score(self, fitted: FittedAgents, x: np.ndarray) -> ScoredSplit:
        """RU: Считает локальные score агентов и агрегирует их на split'е."""

        n_channels = sum(len(group) for group in fitted.groups)
        values = np.asarray(x, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("x должен быть двумерным")
        if values.shape[1] != n_channels:
            raise ValueError("Число каналов в split'ах не совпадает")
        local_scores = [
            agent.score_series(values[:, list(group)])
            for agent, group in zip(fitted.agents, fitted.groups)
        ]
        aggregated, contributions = self._aggregate(
            local_scores,
            fitted.groups,
            n_channels,
            fitted.agent_names,
        )
        agent_scores = np.vstack([entry["score"] for entry in local_scores])
        return ScoredSplit(
            score=aggregated,
            contributions=contributions,
            agent_scores=agent_scores,
        )

    def evaluate(
        self,
        y_validation: np.ndarray,
        score_validation: np.ndarray,
        y_test: np.ndarray,
        score_test: np.ndarray,
        *,
        events_test: Sequence[dict[str, Any]] | None = None,
    ) -> EvaluationResult:
        """RU: Подбирает порог на validation и считает метрики на test."""

        y_validation = np.asarray(y_validation)
        y_test = np.asarray(y_test)
        score_validation = np.asarray(score_validation)
        score_test = np.asarray(score_test)
        if len(y_validation) != len(score_validation):
            raise ValueError("y_validation не совпадает по длине со score")
        if len(y_test) != len(score_test):
            raise ValueError("y_test не совпадает по длине со score")
        threshold, validation_f1 = select_threshold(y_validation, score_validation)
        validation_metrics = summarize(
            y_validation, score_validation, threshold
        )
        test_metrics = summarize(y_test, score_test, threshold)
        test_per_type = (
            per_type_metrics(score_test, list(events_test))
            if events_test is not None
            else None
        )
        return EvaluationResult(
            threshold=float(threshold),
            validation_f1=float(validation_f1),
            validation=validation_metrics,
            test=test_metrics,
            test_per_type=test_per_type,
        )

    def run(
        self,
        grouping: Grouping,
        x_train: np.ndarray,
        x_validation: np.ndarray,
        y_validation: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        *,
        events_test: Sequence[dict[str, Any]] | None = None,
    ) -> GroupedRunResult:
        """RU: Обучает K агентов, агрегирует свидетельства и считает метрики."""

        x_train, n_channels = self._validate_x(
            x_train, grouping, name="x_train"
        )
        x_validation, _ = self._validate_x(
            x_validation,
            grouping,
            name="x_validation",
            n_channels=n_channels,
        )
        x_test, _ = self._validate_x(
            x_test,
            grouping,
            name="x_test",
            n_channels=n_channels,
        )
        y_validation = np.asarray(y_validation)
        y_test = np.asarray(y_test)
        if len(y_validation) != len(x_validation):
            raise ValueError("y_validation не совпадает по длине с x_validation")
        if len(y_test) != len(x_test):
            raise ValueError("y_test не совпадает по длине с x_test")

        fitted = self.fit_agents(grouping, x_train)
        validation_scored = self.score(fitted, x_validation)
        test_scored = self.score(fitted, x_test)
        evaluated = self.evaluate(
            y_validation,
            validation_scored.score,
            y_test,
            test_scored.score,
            events_test=events_test,
        )

        metadata = {
            "runner": self.name,
            "version": self.version,
            "window_size": self.window_size,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lr": self.lr,
            "score_aggregation": self.score_aggregation,
            "aggregator": self.aggregator.name,
            "seed": self.seed,
            "n_channels": n_channels,
            "n_agents": len(fitted.agents),
            "allocation": fitted.plan.allocation,
            "target_parameters": self.target_parameters,
        }
        return GroupedRunResult(
            grouping=grouping,
            budget=fitted.plan,
            threshold=evaluated.threshold,
            validation_f1=evaluated.validation_f1,
            validation=evaluated.validation,
            test=evaluated.test,
            test_per_type=evaluated.test_per_type,
            agent_names=fitted.agent_names,
            agent_parameter_counts=fitted.parameter_counts,
            score_validation=validation_scored.score,
            score_test=test_scored.score,
            contributions_validation=validation_scored.contributions,
            contributions_test=test_scored.contributions,
            agent_scores_validation=validation_scored.agent_scores,
            agent_scores_test=test_scored.agent_scores,
            metadata=metadata,
        )


__all__ = [
    "EvaluationResult",
    "FittedAgents",
    "GroupedRunResult",
    "GroupedRunner",
    "ScoredSplit",
]
