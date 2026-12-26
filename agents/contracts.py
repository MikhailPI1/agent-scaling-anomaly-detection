"""Общие контракты для агентов MAS.

Каждый агент принимает AgentRequest и возвращает AgentResponse.
Это позволяет запускать агентов отдельно и в общем пайплайне.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class AgentStatus(str, Enum):
    """Статус завершения агента."""

    OK = "OK"
    ERROR = "ERROR"
    ABSTAIN = "ABSTAIN"
    TIMEOUT = "TIMEOUT"
    DISCARDED = "DISCARDED"


@dataclass(slots=True)
class AgentRequest:
    """Запрос к агенту.

    window: массив формы (time_steps, n_channels).
    metadata: произвольный контекст (split, группа каналов, trace_id и т.п.).
    trace_id: идентификатор вызова для логов.
    """

    window: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
    trace_id: str = ""


@dataclass(slots=True)
class AgentResponse:
    """Ответ агента.

    score: итоговый балл аномальности.
    confidence: уверенность в балле.
    contributions: вклад каналов, форма (n_channels,).
    status: OK / ERROR / ABSTAIN / TIMEOUT / DISCARDED.
    error: текст ошибки, если status != OK.
    latency_ms: время работы агента.
    """

    agent: str
    status: AgentStatus
    score: float | None = None
    confidence: float | None = None
    contributions: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    latency_ms: float | None = None

    def is_ok(self) -> bool:
        """RU: Проверяет, что ответ агента успешен.

        EN: Return True if the agent response status is OK.
        """
        return self.status is AgentStatus.OK
