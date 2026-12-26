"""Реестр агентов MAS."""

from __future__ import annotations

from typing import Iterable

from agents.base import BaseAgent


class AgentRegistry:
    """Хранит агентов по имени и проверяет их доступность."""

    def __init__(self) -> None:
        """RU: Создаёт пустой реестр агентов.

        EN: Create an empty agent registry.
        """
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent, *, replace: bool = False) -> None:
        """RU: Регистрирует агента по имени.

        EN: Register an agent by its name.
        """
        if agent.name in self._agents and not replace:
            raise ValueError(f"Агент {agent.name!r} уже зарегистрирован")
        self._agents[agent.name] = agent

    def unregister(self, name: str) -> BaseAgent:
        """RU: Удаляет и возвращает агента по имени.

        EN: Remove and return an agent by name.
        """
        if name not in self._agents:
            raise KeyError(f"Агент {name!r} не найден")
        return self._agents.pop(name)

    def get(self, name: str) -> BaseAgent:
        """RU: Возвращает зарегистрированного агента по имени.

        EN: Return a registered agent by name.
        """
        if name not in self._agents:
            raise KeyError(f"Агент {name!r} не найден")
        return self._agents[name]

    def names(self) -> list[str]:
        """RU: Возвращает отсортированные имена агентов.

        EN: Return sorted registered agent names.
        """
        return sorted(self._agents)

    def healthcheck(self) -> dict[str, dict]:
        """RU: Возвращает состояние всех зарегистрированных агентов.

        EN: Return health status for all registered agents.
        """
        return {name: agent.healthcheck() for name, agent in self._agents.items()}

    def __contains__(self, name: str) -> bool:
        """RU: Проверяет, зарегистрировано ли имя агента.

        EN: Check whether an agent name is registered.
        """
        return name in self._agents

    def __len__(self) -> int:
        """RU: Возвращает число зарегистрированных агентов.

        EN: Return the number of registered agents.
        """
        return len(self._agents)

    def __iter__(self) -> Iterable[BaseAgent]:
        """RU: Итерирует по зарегистрированным агентам.

        EN: Iterate over registered agents.
        """
        return iter(self._agents.values())
