"""Общие утилиты запуска H1/H10: конфиг, seed, runner и checkpoint.

Один источник для парсера seed, чтения YAML, выбора `hidden_dim`,
создания `GroupedRunner` и атомарной записи JSON. Запускалки H1/H10
не должны дублировать этот код.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import yaml

if TYPE_CHECKING:
    from agents.grouped_runner import GroupedRunner


_RUNSTORE_SCHEMA_VERSION = 1
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
_CODE_FINGERPRINT_FILES = (
    "agents/aggregator.py",
    "agents/budget.py",
    "agents/contracts.py",
    "agents/data.py",
    "agents/grouped_runner.py",
    "agents/lstm_agent.py",
    "agents/selector.py",
    "agents/synthetic.py",
    "evaluation/events.py",
    "evaluation/metrics.py",
    "evaluation/stats.py",
    "experiments/common.py",
)


def canonical_json(payload: Any) -> str:
    """RU: Каноническая JSON-сериализация для хэшей и идентификаторов."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def config_fingerprint(
    config: dict[str, Any],
    *,
    n_random_draws: int,
    k_grid: Sequence[int] | None = None,
) -> str:
    """RU: SHA-256 от конфига и параметров запуска (без путей и времени)."""

    payload = {
        "config": config,
        "n_random_draws": int(n_random_draws),
        "k_grid": None if k_grid is None else [int(item) for item in k_grid],
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def code_fingerprint(paths: Sequence[str | Path] | None = None) -> str:
    """RU: SHA-256 исходников, влияющих на результат обучения/оценки.

    По умолчанию хэширует фиксированный набор модулей репозитория. Пути
    передаются только для тестов; содержимое файлов смешивается с относительным
    путём, поэтому переименование модуля тоже меняет отпечаток.
    """

    if paths is None:
        resolved = [(_REPOSITORY_ROOT / item) for item in _CODE_FINGERPRINT_FILES]
        labelled = list(zip(_CODE_FINGERPRINT_FILES, resolved))
    else:
        labelled = [
            (Path(item).as_posix(), Path(item).resolve()) for item in paths
        ]

    digest = hashlib.sha256()
    for label, path in labelled:
        digest.update(label.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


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

    В манифесте сохраняются хэши конфига и кода, а также ``run_id``. При
    ``append=True`` существующий файл должен иметь тот же манифест: старые
    строки от другого конфига/версии кода молча не смешиваются с новыми.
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
        self.config_hash = config_fingerprint(
            config,
            n_random_draws=self.n_random_draws,
            k_grid=self.k_grid,
        )
        self.code_hash = code_fingerprint()
        manifest_core = {
            "schema_version": _RUNSTORE_SCHEMA_VERSION,
            "config_hash": self.config_hash,
            "code_hash": self.code_hash,
            "n_random_draws": self.n_random_draws,
            "k_grid": self.k_grid,
        }
        self.run_id = hashlib.sha256(
            canonical_json(manifest_core).encode("utf-8")
        ).hexdigest()
        self.manifest = {**manifest_core, "run_id": self.run_id}

        if append and self.output.exists():
            payload = json.loads(self.output.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError(
                    f"RunStore: файл {self.output} повреждён (ожидался JSON-объект)"
                )
            existing_manifest = payload.get("manifest")
            if not isinstance(existing_manifest, dict):
                raise RuntimeError(
                    f"RunStore: файл {self.output} создан без манифеста "
                    f"(legacy-формат); append запрещён, чтобы не смешивать "
                    f"результаты с новым run_id={self.run_id}. "
                    "Запустите без --append или укажите новый --output."
                )
            if existing_manifest != self.manifest:
                raise RuntimeError(
                    f"RunStore: несовместимый манифест в {self.output}: "
                    f"existing run_id={existing_manifest.get('run_id')!r}, "
                    f"new run_id={self.run_id!r}. Конфиг или код изменились; "
                    "append запрещён. Запустите без --append или укажите "
                    "новый --output."
                )
            self.rows = list(payload.get("results", []))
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
            "manifest": self.manifest,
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
    "code_fingerprint",
    "config_fingerprint",
    "format_value",
    "load_config",
    "parse_seeds",
    "resolve_hidden_grid",
]
