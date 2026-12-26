"""Общие утилиты запуска H1/H10: конфиг, seed, runner и checkpoint.

Один источник для парсера seed, чтения YAML, выбора `hidden_dim`,
создания `GroupedRunner` и атомарной записи JSON. Запускалки H1/H10
не должны дублировать этот код.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import yaml

if TYPE_CHECKING:
    from agents.grouped_runner import GroupedRunner


def parse_seeds(value: str | None) -> list[int] | None:
    """RU: Разбирает `--seed-list 0,1,2`; None, если список не задан."""

    if not value:
        return None
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def load_config(path: str | Path) -> dict[str, Any]:
    """RU: Читает YAML-конфиг эксперимента."""

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def resolve_hidden_grid(config: dict[str, Any]) -> list[int] | None:
    """RU: `hidden_grid: exact` → 8..hidden_max (по умолчанию 160)."""

    hidden_grid = config.get("hidden_grid")
    if hidden_grid == "exact":
        hidden_max = int(config.get("hidden_max", 160))
        return list(range(8, hidden_max + 1))
    return hidden_grid


def build_runner(
    config: dict[str, Any],
    *,
    epochs: int,
    hidden_grid: Sequence[int] | None,
    seed: int,
) -> GroupedRunner:
    """RU: Собирает `GroupedRunner` из общего конфига H1/H10."""

    from agents.grouped_runner import GroupedRunner

    return GroupedRunner(
        window_size=int(config["window_size"]),
        hidden_dim=int(config.get("hidden_dim", 64)),
        latent_dim=int(config.get("latent_dim", 32)),
        num_layers=int(config.get("num_layers", 1)),
        epochs=epochs,
        batch_size=int(config.get("batch_size", 64)),
        lr=float(config.get("lr", 1e-3)),
        score_aggregation=str(config.get("score_aggregation", "mean")),
        seed=seed,
        target_parameters=config.get("target_parameters"),
        hidden_grid=hidden_grid,
        allocation=str(config.get("allocation", "equal")),
    )


def format_value(value: float | None, digits: int = 4, signed: bool = False) -> str:
    """RU: Форматирует число для Markdown; NaN/None → `n/a`."""

    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """RU: Атомарно пишет JSON через `.tmp` + `replace`."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(target)


class RunStore:
    """RU: Накопитель строк результата с checkpoint после каждого прогона.

    Ключ строки: (seed, k, strategy, draw); для H1 `k=0`.
    """

    def __init__(
        self,
        output: str | Path,
        *,
        append: bool,
        seeds: Sequence[int],
        n_random_draws: int,
        config: dict[str, Any],
        k_grid: Sequence[int] | None = None,
    ) -> None:
        self.output = Path(output)
        self.config = config
        self.n_random_draws = int(n_random_draws)
        self.k_grid = list(k_grid) if k_grid is not None else None

        if append and self.output.exists():
            payload = json.loads(self.output.read_text(encoding="utf-8"))
            self.rows: list[dict[str, Any]] = list(payload.get("results", []))
            existing = [int(item) for item in payload.get("seeds", [])]
            self.seeds = sorted(set(existing) | {int(seed) for seed in seeds})
        else:
            self.rows = []
            self.seeds = sorted({int(seed) for seed in seeds})

        self._seen = {self.key_from_row(row) for row in self.rows}

    @staticmethod
    def key(
        seed: int,
        strategy: str,
        draw: int,
        k: int = 0,
    ) -> tuple[int, int, str, int]:
        return (int(seed), int(k), str(strategy), int(draw))

    @classmethod
    def key_from_row(cls, row: dict[str, Any]) -> tuple[int, int, str, int]:
        return cls.key(
            seed=int(row["seed"]),
            strategy=str(row["strategy"]),
            draw=int(row["draw"]),
            k=int(row.get("k", 0)),
        )

    def has(self, key: tuple[int, int, str, int]) -> bool:
        return key in self._seen

    def add(self, key: tuple[int, int, str, int], row: dict[str, Any]) -> None:
        if key in self._seen:
            return
        self.rows.append(row)
        self._seen.add(key)
        self.save()

    def save(self) -> None:
        payload: dict[str, Any] = {
            "config": self.config,
            "seeds": sorted(
                {int(row["seed"]) for row in self.rows} | set(self.seeds)
            ),
            "n_random_draws": self.n_random_draws,
            "n_results": len(self.rows),
            "results": self.rows,
        }
        if self.k_grid is not None:
            payload["k_grid"] = self.k_grid
        atomic_write_json(self.output, payload)


__all__ = [
    "RunStore",
    "atomic_write_json",
    "build_runner",
    "format_value",
    "load_config",
    "parse_seeds",
    "resolve_hidden_grid",
]
