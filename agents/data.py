"""Общий слой данных: split и контракт одного отрезка.

`DatasetSplit` — минимальный контракт для экспериментов:
`x`, `y`, `events`, имя и metadata. `split_series` режет один ряд на
train/validation/test, обрезая события по границам split'ов.

Это не базовый класс эксперимента: H9/H1 используют общий контракт,
но сохраняют свои генераторы и протоколы.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class DatasetSplit:
    """RU: Один split временного ряда."""

    x: np.ndarray
    y: np.ndarray
    events: tuple[dict[str, Any], ...] = ()
    name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def to_summary(self) -> dict[str, Any]:
        """RU: Сводка без массивов (для JSON)."""

        return {
            "name": self.name,
            "n_steps": len(self),
            "n_channels": int(self.x.shape[1]) if self.x.ndim == 2 else None,
            "n_events": len(self.events),
            "n_anomaly_points": int(np.sum(self.y > 0)),
            "metadata": dict(self.metadata),
        }


def _slice_events(
    events: Iterable[dict[str, Any]],
    start: int,
    stop: int,
) -> tuple[dict[str, Any], ...]:
    sliced: list[dict[str, Any]] = []
    for event in events:
        event_start = max(int(event["start"]), start)
        event_stop = min(int(event["stop"]), stop)
        if event_stop <= event_start:
            continue
        item = dict(event)
        item["start"] = event_start - start
        item["stop"] = event_stop - start
        sliced.append(item)
    return tuple(sliced)


def split_series(
    x: np.ndarray,
    y: np.ndarray | None,
    events: Iterable[dict[str, Any]] | None,
    train_size: int,
    validation_size: int,
    test_size: int,
) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    """RU: Хронологический split одного ряда.

    Границы: [0, train), [train, train+val), [train+val, total).
    События обрезаются по границам и получают локальные индексы.
    """

    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError(f"Ожидался двумерный x, получено {x.shape}")
    total, n_channels = x.shape
    sizes = (int(train_size), int(validation_size), int(test_size))
    if any(size < 0 for size in sizes):
        raise ValueError("Размеры split'ов должны быть >= 0")
    if sum(sizes) != total:
        raise ValueError(
            f"Сумма split'ов {sum(sizes)} не равна длине ряда {total}"
        )

    if y is None:
        y_array = np.zeros(total, dtype=np.int8)
    else:
        y_array = np.asarray(y)
        if y_array.shape != (total,):
            raise ValueError(f"y должен иметь форму ({total},), получено {y_array.shape}")
    event_list = list(events or ())

    bounds = [0, sizes[0], sizes[0] + sizes[1], total]
    names = ("train", "validation", "test")
    result: list[DatasetSplit] = []
    for index, name in enumerate(names):
        start, stop = bounds[index], bounds[index + 1]
        result.append(
            DatasetSplit(
                x=x[start:stop],
                y=y_array[start:stop],
                events=_slice_events(event_list, start, stop),
                name=name,
                metadata={
                    "source_start": start,
                    "source_stop": stop,
                    "n_channels": n_channels,
                },
            )
        )
    return result[0], result[1], result[2]


__all__ = ["DatasetSplit", "split_series"]
