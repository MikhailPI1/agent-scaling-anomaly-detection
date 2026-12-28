"""Агрегаторы свидетельств агентов MAS.

MVP-агрегация: `mean` и `max`. Агрегатор принимает `AgentResponse` от
локальных агентов и возвращает одно решение на окно/точку.

Правила:
- учитываются только `status=OK` с конечным `score`;
- `ERROR/ABSTAIN/TIMEOUT/DISCARDED` попадают в `discarded` и не влияют на score;
- если валидных свидетельств нет, результат имеет `status=ABSTAIN`;
- `contributions` локальны для группы агента; если передан `channel_groups`,
  агрегатор собирает глобальный поканальный вектор.

Это намеренно простой слой: weighted mean, Dempster–Shafer и attention —
следующие шаги (H2/H3), не MVP.

Пример:
    grouping = selector.select(4)
    responses = [agent.run(AgentRequest(window=x_group)) for agent in agents]
    result = MeanAggregator().aggregate(
        responses,
        channel_groups=grouping.groups,
        n_channels=x.shape[1],
    )
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from agents.contracts import AgentResponse, AgentStatus

AggregationStrategy = Literal["mean", "max"]


@dataclass(frozen=True)
class DiscardedAgent:
    """RU: Свидетельство, исключённое из агрегации."""

    agent: str
    status: AgentStatus
    reason: str


@dataclass(frozen=True)
class AggregationResult:
    """RU: Итог агрегации свидетельств.

    `score` — итоговый балл; `None`, если валидных свидетельств нет.
    `status` — `OK`, если хотя бы одно свидетельство учтено, иначе `ABSTAIN`.
    `contributions` — локальные или глобальные вклады каналов.
    """

    score: float | None
    status: AgentStatus
    used_agents: tuple[str, ...]
    discarded: tuple[DiscardedAgent, ...]
    contributions: np.ndarray | None = None
    confidence: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "status": self.status.value,
            "used_agents": list(self.used_agents),
            "discarded": [
                {
                    "agent": item.agent,
                    "status": item.status.value,
                    "reason": item.reason,
                }
                for item in self.discarded
            ],
            "contributions": (
                None
                if self.contributions is None
                else [float(value) for value in np.asarray(self.contributions).ravel()]
            ),
            "confidence": self.confidence,
            "metadata": dict(self.metadata),
        }


def _as_group(group: Sequence[int]) -> list[int]:
    return [int(index) for index in group]


def _valid_entries(
    responses: Sequence[AgentResponse],
) -> tuple[list[tuple[int, AgentResponse]], list[DiscardedAgent]]:
    """RU: Делит ответы на валидные и отброшенные."""

    valid: list[tuple[int, AgentResponse]] = []
    discarded: list[DiscardedAgent] = []
    for index, response in enumerate(responses):
        if response.status is not AgentStatus.OK:
            reason = response.error or response.status.value
            discarded.append(
                DiscardedAgent(
                    agent=response.agent,
                    status=response.status,
                    reason=reason,
                )
            )
            continue
        score = response.score
        if score is None or not np.isfinite(score):
            discarded.append(
                DiscardedAgent(
                    agent=response.agent,
                    status=response.status,
                    reason="missing_or_nonfinite_score",
                )
            )
            continue
        valid.append((index, response))
    return valid, discarded


def _mean_confidence(responses: Sequence[AgentResponse]) -> float | None:
    values = [
        float(response.confidence)
        for response in responses
        if response.confidence is not None
        and np.isfinite(float(response.confidence))
    ]
    return float(np.mean(values)) if values else None


def _combine_contributions(
    valid: Sequence[tuple[int, AgentResponse]],
    channel_groups: Sequence[Sequence[int]] | None,
    n_channels: int | None,
    strategy: str,
    winner: tuple[int, AgentResponse] | None = None,
) -> tuple[np.ndarray | None, str | None]:
    """RU: Собирает локальные вклады в глобальный вектор, если заданы группы."""

    if not valid:
        return None, None

    if channel_groups is not None:
        groups = [_as_group(group) for group in channel_groups]
        if n_channels is None:
            n_channels = max(
                (max(group) + 1 for group in groups if group),
                default=0,
            )
        if n_channels < 1:
            return None, None
        for group in groups:
            if any(index < 0 or index >= n_channels for index in group):
                raise ValueError("Индекс канала в channel_groups вне диапазона")

        if strategy == "max":
            if winner is None:
                return None, None
            original_index, response = winner
            group = groups[original_index]
            if response.contributions is None:
                return None, None
            values = np.asarray(response.contributions, dtype=float).ravel()
            if len(values) != len(group):
                return None, None
            result = np.full(n_channels, np.nan, dtype=float)
            for channel, value in zip(group, values):
                if np.isfinite(value):
                    result[channel] = value
            return result, "global"

        sums = np.zeros(n_channels, dtype=float)
        counts = np.zeros(n_channels, dtype=float)
        for original_index, response in valid:
            if response.contributions is None:
                continue
            group = groups[original_index]
            values = np.asarray(response.contributions, dtype=float).ravel()
            if len(values) != len(group):
                continue
            for channel, value in zip(group, values):
                if np.isfinite(value):
                    sums[channel] += value
                    counts[channel] += 1.0
        if counts.sum() == 0:
            return None, None
        result = np.full(n_channels, np.nan, dtype=float)
        present = counts > 0
        result[present] = sums[present] / counts[present]
        return result, "global"

    arrays = [
        np.asarray(response.contributions, dtype=float).ravel()
        for _, response in valid
        if response.contributions is not None
    ]
    if not arrays:
        return None, None
    if len({array.shape for array in arrays}) != 1:
        return None, None

    if strategy == "max":
        if winner is None:
            return None, None
        response = winner[1]
        if response.contributions is None:
            return None, None
        return np.asarray(response.contributions, dtype=float).ravel(), "local"

    return np.mean(np.stack(arrays, axis=0), axis=0), "local"


class Aggregator(ABC):
    """RU: Базовый интерфейс агрегатора свидетельств."""

    name = "aggregator"
    version = "0.1.0"

    @abstractmethod
    def aggregate(
        self,
        responses: Sequence[AgentResponse],
        *,
        channel_groups: Sequence[Sequence[int]] | None = None,
        n_channels: int | None = None,
    ) -> AggregationResult:
        """RU: Агрегирует ответы агентов в одно решение."""

    def describe(self) -> dict[str, Any]:
        return {"aggregator": self.name, "version": self.version}

    def healthcheck(self) -> dict[str, Any]:
        return {
            "aggregator": self.name,
            "version": self.version,
            "status": "ok",
        }


class MeanAggregator(Aggregator):
    """RU: Среднее по score, confidence и вкладам валидных агентов."""

    name = "mean_aggregator"

    def aggregate(
        self,
        responses: Sequence[AgentResponse],
        *,
        channel_groups: Sequence[Sequence[int]] | None = None,
        n_channels: int | None = None,
    ) -> AggregationResult:
        if channel_groups is not None and len(channel_groups) != len(responses):
            raise ValueError(
                "channel_groups должен быть параллелен responses"
            )
        valid, discarded = _valid_entries(responses)
        if not valid:
            return AggregationResult(
                score=None,
                status=AgentStatus.ABSTAIN,
                used_agents=(),
                discarded=tuple(discarded),
                metadata={
                    "aggregator": self.name,
                    "version": self.version,
                    "strategy": "mean",
                    "n_total": len(responses),
                    "n_valid": 0,
                    "n_discarded": len(discarded),
                },
            )

        scores = np.array([float(response.score) for _, response in valid])
        contributions, scope = _combine_contributions(
            valid,
            channel_groups,
            n_channels,
            strategy="mean",
        )
        return AggregationResult(
            score=float(np.mean(scores)),
            status=AgentStatus.OK,
            used_agents=tuple(response.agent for _, response in valid),
            discarded=tuple(discarded),
            contributions=contributions,
            confidence=_mean_confidence([response for _, response in valid]),
            metadata={
                "aggregator": self.name,
                "version": self.version,
                "strategy": "mean",
                "n_total": len(responses),
                "n_valid": len(valid),
                "n_discarded": len(discarded),
                "contributions_scope": scope,
            },
        )


class MaxAggregator(Aggregator):
    """RU: Максимум по score; вклады берутся у агента-победителя."""

    name = "max_aggregator"

    def aggregate(
        self,
        responses: Sequence[AgentResponse],
        *,
        channel_groups: Sequence[Sequence[int]] | None = None,
        n_channels: int | None = None,
    ) -> AggregationResult:
        if channel_groups is not None and len(channel_groups) != len(responses):
            raise ValueError(
                "channel_groups должен быть параллелен responses"
            )
        valid, discarded = _valid_entries(responses)
        if not valid:
            return AggregationResult(
                score=None,
                status=AgentStatus.ABSTAIN,
                used_agents=(),
                discarded=tuple(discarded),
                metadata={
                    "aggregator": self.name,
                    "version": self.version,
                    "strategy": "max",
                    "n_total": len(responses),
                    "n_valid": 0,
                    "n_discarded": len(discarded),
                },
            )

        winner = max(valid, key=lambda item: float(item[1].score))
        contributions, scope = _combine_contributions(
            valid,
            channel_groups,
            n_channels,
            strategy="max",
            winner=winner,
        )
        winner_response = winner[1]
        confidence = winner_response.confidence
        if confidence is not None:
            confidence = float(confidence)
            if not np.isfinite(confidence):
                confidence = None
        return AggregationResult(
            score=float(winner_response.score),
            status=AgentStatus.OK,
            used_agents=tuple(response.agent for _, response in valid),
            discarded=tuple(discarded),
            contributions=contributions,
            confidence=confidence,
            metadata={
                "aggregator": self.name,
                "version": self.version,
                "strategy": "max",
                "n_total": len(responses),
                "n_valid": len(valid),
                "n_discarded": len(discarded),
                "winner": winner_response.agent,
                "contributions_scope": scope,
            },
        )


def make_aggregator(strategy: str) -> Aggregator:
    """RU: Фабрика агрегаторов MVP: `mean` или `max`."""

    normalized = strategy.strip().lower()
    if normalized in ("mean", "mean_aggregator"):
        return MeanAggregator()
    if normalized in ("max", "max_aggregator"):
        return MaxAggregator()
    raise ValueError(f"Неизвестная стратегия агрегации: {strategy!r}")


def aggregate_fast_arrays(
    aggregator: Aggregator,
    score_dicts: Sequence[dict[str, np.ndarray]],
    groups: Sequence[Sequence[int]],
    n_channels: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """RU: Векторизованная агрегация mean/max по временной оси.

    Эквивалентна построчной агрегации через ``MeanAggregator``/``MaxAggregator``
    с ``channel_groups``: учитываются только конечные score, вклады берутся
    у валидных агентов (для max — у победителя в каждом моменте времени).
    """
    if not isinstance(aggregator, (MeanAggregator, MaxAggregator)):
        raise TypeError("aggregate_fast_arrays поддерживает только mean/max")
    if len(score_dicts) != len(groups):
        raise ValueError("Число агентов и групп должно совпадать")
    lengths = {np.asarray(item["score"]).size for item in score_dicts}
    if len(lengths) != 1:
        raise ValueError("Все агенты должны давать score одинаковой длины")
    n_steps = int(lengths.pop())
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

    if isinstance(aggregator, MaxAggregator):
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
            rows = finite[agent_index]
            contributions[np.ix_(rows, list(group))] = values[rows]

    has_contributions = bool(np.isfinite(contributions).any())
    return score, contributions if has_contributions else None


def aggregate_timestep_arrays(
    aggregator: Aggregator,
    score_dicts: Sequence[dict[str, np.ndarray]],
    groups: Sequence[Sequence[int]],
    n_channels: int,
    agent_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray | None]:
    """RU: Эталонная построчная агрегация через интерфейс ``Aggregator``."""
    lengths = {len(item["score"]) for item in score_dicts}
    if len(lengths) != 1:
        raise ValueError("Все агенты должны давать score одинаковой длины")
    n_steps = int(lengths.pop())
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

        aggregated = aggregator.aggregate(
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


__all__ = [
    "AggregationResult",
    "AggregationStrategy",
    "Aggregator",
    "DiscardedAgent",
    "MaxAggregator",
    "MeanAggregator",
    "aggregate_fast_arrays",
    "aggregate_timestep_arrays",
    "make_aggregator",
]
