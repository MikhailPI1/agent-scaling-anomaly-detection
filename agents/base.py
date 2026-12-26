"""Базовый класс агента MAS.

Все агенты наследуются от BaseAgent и реализуют `_predict`.
Обёртка `run` добавляет тайминг и перехват ошибок, чтобы упавший агент
возвращал AgentResponse(status=ERROR), а не ломал весь пайплайн.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter
from typing import Any

from agents.contracts import AgentRequest, AgentResponse, AgentStatus


class BaseAgent(ABC):
    """Общий контракт агента."""

    name: str = "base_agent"
    version: str = "0.1.0"
    capabilities: tuple[str, ...] = ()

    @abstractmethod
    def _predict(self, request: AgentRequest) -> AgentResponse:
        """RU: Внутренняя логика агента. Исключения перехватываются в `run`.

        EN: Execute the agent-specific prediction logic.
        """

    def run(self, request: AgentRequest) -> AgentResponse:
        """RU: Публичный вызов агента: тайминг + изоляция ошибок.

        EN: Run the agent with timing and error isolation.
        """

        started = perf_counter()
        try:
            response = self._predict(request)
        except Exception as exc:  # noqa: BLE001
            return AgentResponse(
                agent=self.name,
                status=AgentStatus.ERROR,
                error=f"{type(exc).__name__}: {exc}",
                latency_ms=(perf_counter() - started) * 1000.0,
                metadata={"version": self.version},
            )

        if not response.agent:
            response.agent = self.name
        if response.latency_ms is None:
            response.latency_ms = (perf_counter() - started) * 1000.0
        response.metadata.setdefault("version", self.version)
        return response

    def healthcheck(self) -> dict[str, Any]:
        """RU: Проверка доступности агента.

        EN: Return agent health, version, and capabilities.
        """

        return {
            "agent": self.name,
            "version": self.version,
            "capabilities": list(self.capabilities),
            "status": "ok",
        }

    def describe(self) -> dict[str, Any]:
        """RU: Возвращает краткое описание агента.

        EN: Return a short agent description.
        """
        return {
            "agent": self.name,
            "version": self.version,
            "capabilities": list(self.capabilities),
        }
