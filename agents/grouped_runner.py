"""Grouped runner: \(K\) локальных LSTM-агентов + aggregator.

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

from agents.aggregator import Aggregator, MaxAggregator, MeanAggregator
from agents.budget import BudgetMatcher, BudgetPlan
from agents.contracts import AgentResponse, AgentStatus
from agents.lstm_agent import LSTMAgent
from agents.selector import Grouping
from evaluation.metrics import per_type_metrics, select_threshold, summarize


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

        lengths = {np.asarray(item["score"]).size for item in score_dicts}
        if len(lengths) != 1:
            raise ValueError("Все агенты должны давать score одинаковой длины")
        n_steps = lengths.pop()
        local_scores = np.vstack(
            [np.asarray(item["score"], dtype=float).ravel() for item in score_dicts]
        )
        if local_scores.shape != (len(score_dicts), n_steps):
            raise ValueError("score должен быть одномерным рядом длины n_steps")
        finite = np.isfinite(local_scores)

        contributions = np.full((n_steps, n_channels), np.nan, dtype=float)
        local_contributions: list[np.ndarray | None] = []
        for item, group in zip(score_dicts, groups):
            values = np.asarray(item["contributions"], dtype=float)
            local_contributions.append(
                values if values.shape == (n_steps, len(group)) else None
            )

        if isinstance(self.aggregator, MaxAggregator):
            masked = np.where(finite, local_scores, -np.inf)
            winner = np.argmax(masked, axis=0)
            rows = np.arange(n_steps)
            has = finite.any(axis=0)
            score = np.full(n_steps, np.nan, dtype=float)
            score[has] = local_scores[winner[has], rows[has]]
            for agent_index, group in enumerate(groups):
                values = local_contributions[agent_index]
                if values is None:
                    continue
                mask = has & (winner == agent_index)
                if mask.any():
                    block = contributions[mask]
                    block[:, list(group)] = values[mask]
                    contributions[mask] = block
        else:
            counts = finite.sum(axis=0)
            score = np.full(n_steps, np.nan, dtype=float)
            present = counts > 0
            score[present] = (
                np.where(finite, local_scores, 0.0).sum(axis=0)[present]
                / counts[present]
            )
            for agent_index, group in enumerate(groups):
                values = local_contributions[agent_index]
                if values is None:
                    continue
                contributions[:, list(group)] = values

        has_contributions = bool(np.isfinite(contributions).any())
        return score, contributions if has_contributions else None

    def _aggregate_by_timestep(
        self,
        score_dicts: Sequence[dict[str, np.ndarray]],
        groups: Sequence[Sequence[int]],
        n_channels: int,
        agent_names: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """RU: Построчная агрегация через `Aggregator` (кастомные стратегии)."""

        lengths = {len(item["score"]) for item in score_dicts}
        if len(lengths) != 1:
            raise ValueError("Все агенты должны давать score одинаковой длины")
        n_steps = lengths.pop()
        score = np.full(n_steps, np.nan, dtype=np.float64)
        contributions = np.full((n_steps, n_channels), np.nan, dtype=np.float64)

        for timestep in range(n_steps):
            responses: list[AgentResponse] = []
            response_groups: list[Sequence[int]] = []
            for agent_index, (scores, group) in enumerate(zip(score_dicts, groups)):
                value = float(scores["score"][timestep])
                if not np.isfinite(value):
                    continue
                confidence = float(scores["confidence"][timestep])
                if not np.isfinite(confidence):
                    confidence = float("nan")
                agent_contributions = scores["contributions"][timestep]
                responses.append(
                    AgentResponse(
                        agent=agent_names[agent_index],
                        status=AgentStatus.OK,
                        score=value,
                        confidence=confidence,
                        contributions=np.asarray(
                            agent_contributions,
                            dtype=float,
                        ).ravel(),
                    )
                )
                response_groups.append(group)

            aggregated = self.aggregator.aggregate(
                responses,
                channel_groups=response_groups,
                n_channels=n_channels,
            )
            if aggregated.score is not None:
                score[timestep] = float(aggregated.score)
            if aggregated.contributions is not None:
                contributions[timestep] = aggregated.contributions

        has_contributions = bool(np.isfinite(contributions).any())
        return score, contributions if has_contributions else None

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

        x_train = np.asarray(x_train, dtype=np.float64)
        x_validation = np.asarray(x_validation, dtype=np.float64)
        x_test = np.asarray(x_test, dtype=np.float64)
        y_validation = np.asarray(y_validation)
        y_test = np.asarray(y_test)

        if x_train.ndim != 2:
            raise ValueError("x_train должен быть двумерным")
        if x_validation.ndim != 2 or x_test.ndim != 2:
            raise ValueError("x_validation/x_test должны быть двумерными")
        n_channels = int(x_train.shape[1])
        if grouping.n_channels != n_channels:
            raise ValueError("grouping.n_channels не совпадает с числом каналов")
        if grouping.channel_indices != tuple(range(n_channels)):
            raise ValueError("Grouping должен покрывать все каналы ровно один раз")
        if x_validation.shape[1] != n_channels or x_test.shape[1] != n_channels:
            raise ValueError("Число каналов в split'ах не совпадает")
        if len(y_validation) != len(x_validation):
            raise ValueError("y_validation не совпадает по длине с x_validation")
        if len(y_test) != len(x_test):
            raise ValueError("y_test не совпадает по длине с x_test")

        groups = [tuple(group) for group in grouping.groups]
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

        agents: list[LSTMAgent] = []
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

        validation_scores = [
            agent.score_series(x_validation[:, list(group)])
            for agent, group in zip(agents, groups)
        ]
        test_scores = [
            agent.score_series(x_test[:, list(group)])
            for agent, group in zip(agents, groups)
        ]
        score_validation, contributions_validation = self._aggregate(
            validation_scores,
            groups,
            n_channels,
            agent_names,
        )
        score_test, contributions_test = self._aggregate(
            test_scores,
            groups,
            n_channels,
            agent_names,
        )

        agent_scores_validation = np.vstack(
            [entry["score"] for entry in validation_scores]
        )
        agent_scores_test = np.vstack([entry["score"] for entry in test_scores])

        threshold, validation_f1 = select_threshold(y_validation, score_validation)
        validation_metrics = summarize(y_validation, score_validation, threshold)
        test_metrics = summarize(y_test, score_test, threshold)
        test_per_type = (
            per_type_metrics(score_test, list(events_test))
            if events_test is not None
            else None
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
            "n_agents": len(agents),
            "allocation": plan.allocation,
            "target_parameters": self.target_parameters,
        }
        return GroupedRunResult(
            grouping=grouping,
            budget=plan,
            threshold=float(threshold),
            validation_f1=float(validation_f1),
            validation=validation_metrics,
            test=test_metrics,
            test_per_type=test_per_type,
            agent_names=tuple(agent_names),
            agent_parameter_counts=tuple(parameter_counts),
            score_validation=score_validation,
            score_test=score_test,
            contributions_validation=contributions_validation,
            contributions_test=contributions_test,
            agent_scores_validation=agent_scores_validation,
            agent_scores_test=agent_scores_test,
            metadata=metadata,
        )


__all__ = ["GroupedRunResult", "GroupedRunner"]
