r"""Selector групп каналов по корреляции.

Математическая база (H1):
- \(\\rho_{ij}\) — Pearson correlation каналов на train;
- \(R(g)=\\sum_k\\sum_{i<j\\in S_k}\\rho_{ij}^2\) — сохранённая корреляция;
- для случайного равномерного разбиения
  \(\\mathbb E[R(g_{\\text{rand}})] = p_K R_{\\text{total}}\),
  \(p_K=(D-K)/(K(D-1))\);
- `corr_clusters` — жадное агломеративное слияние, максимизирующее
  прирост \(R(g)\) на каждом шаге (O(D^3), детерминировано).

Это не точная NP-трудная correlation clustering, а стандартная
агломеративная аппроксимация, напрямую оптимизирующая \(R(g)\).
Оценка сверху — `oracle_groups`, если известны истинные кластеры.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence

import numpy as np

Strategy = Literal[
    "corr_clusters",
    "random_groups",
    "random_groups_sized",
    "per_channel",
    "oracle",
    "monolith",
]


def correlation_matrix(x: np.ndarray) -> np.ndarray:
    """RU: Pearson correlation по столбцам; константные каналы дают 0.

    EN: Column-wise Pearson correlation; constant channels get 0 off-diagonal.
    """

    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Ожидался двумерный массив, получено {x.shape}")
    n_steps, n_channels = x.shape
    if n_steps < 2:
        raise ValueError("Для корреляции нужно хотя бы 2 наблюдения")
    if n_channels < 1:
        raise ValueError("Нужен хотя бы один канал")

    std = x.std(axis=0)
    z = np.zeros_like(x)
    valid = std > 1e-12
    if valid.any():
        z[:, valid] = (x[:, valid] - x[:, valid].mean(axis=0)) / std[valid]

    corr = z.T @ z / float(n_steps)
    corr = np.clip(corr, -1.0, 1.0)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 1.0)
    return corr


def p_k(n_channels: int, n_groups: int) -> float:
    r"""RU: Вероятность, что случайная пара попадёт в одну группу.

    \(p_K=(D-K)/(K(D-1))\) — частный случай формулы
    :func:`group_pair_probability` для **равных** размеров групп
    (\(D\) делится на \(K\) без остатка). Для неравных групп используйте
    :func:`group_pair_probability`.
    """

    if n_channels < 2:
        if n_groups == 1:
            return 1.0
        raise ValueError("Для n_channels < 2 допустимо только K=1")
    if not 1 <= n_groups <= n_channels:
        raise ValueError(f"K должно быть в [1, {n_channels}], получено {n_groups}")
    if n_groups == 1:
        return 1.0
    if n_groups == n_channels:
        return 0.0
    return (n_channels - n_groups) / (n_groups * (n_channels - 1))


def group_pair_probability(groups: Iterable[Iterable[int]]) -> float:
    r"""RU: Вероятность, что случайная пара каналов попадёт в одну группу.

    Для размеров групп \(n_1,\dots,n_K\) и \(D=\sum_k n_k\):
    \(p(g)=\sum_k n_k(n_k-1)/(D(D-1))\).
    Формула ``p_k`` — её частный случай при равных \(n_k\).
    """

    sizes = [len(tuple(group)) for group in groups]
    n_channels = sum(sizes)
    if n_channels < 2:
        if len(sizes) == 1:
            return 1.0
        raise ValueError("Для n_channels < 2 допустима только одна группа")
    if any(size < 1 for size in sizes):
        raise ValueError("Пустая группа недопустима")
    return float(sum(size * (size - 1) for size in sizes)) / float(
        n_channels * (n_channels - 1)
    )


def total_pair_correlation(corr: np.ndarray) -> float:
    r"""RU: \(R_{\text{total}}=\sum_{i<j}\rho_{ij}^2\)."""

    corr = np.asarray(corr, dtype=np.float64)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("Ожидалась квадратная матрица корреляций")
    return float(np.sum(np.triu(corr, k=1) ** 2))


def preserved_correlation(
    corr: np.ndarray,
    groups: Iterable[Iterable[int]],
) -> float:
    r"""RU: \(R(g)=\sum_k\sum_{i<j\in S_k}\rho_{ij}^2\)."""

    corr = np.asarray(corr, dtype=np.float64)
    total = 0.0
    for group in groups:
        indices = list(group)
        for position, i in enumerate(indices):
            for j in indices[position + 1 :]:
                total += float(corr[i, j] ** 2)
    return total


def _normalize_groups(
    groups: Iterable[Iterable[int]],
    n_channels: int,
) -> tuple[tuple[int, ...], ...]:
    normalized: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for group in groups:
        indices = tuple(sorted(int(index) for index in group))
        if not indices:
            raise ValueError("Пустая группа недопустима")
        if len(set(indices)) != len(indices):
            raise ValueError(f"Дубликаты каналов в группе: {indices}")
        for index in indices:
            if index < 0 or index >= n_channels:
                raise ValueError(f"Канал {index} вне диапазона [0, {n_channels})")
            if index in seen:
                raise ValueError(f"Канал {index} встречается в нескольких группах")
            seen.add(index)
        normalized.append(indices)

    expected = set(range(n_channels))
    if seen != expected:
        missing = sorted(expected - seen)
        raise ValueError(f"Не все каналы покрыты; отсутствуют: {missing}")

    normalized.sort(key=lambda group: group[0])
    return tuple(normalized)


def random_groups(
    n_channels: int,
    n_groups: int,
    seed: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """RU: Случайное равномерное разбиение на K групп.

    EN: Random balanced partition into K groups.
    """

    if not 1 <= n_groups <= n_channels:
        raise ValueError(f"K должно быть в [1, {n_channels}], получено {n_groups}")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_channels)
    base, remainder = divmod(n_channels, n_groups)
    groups: list[tuple[int, ...]] = []
    start = 0
    for group_index in range(n_groups):
        size = base + (1 if group_index < remainder else 0)
        group = tuple(sorted(int(index) for index in permutation[start : start + size]))
        groups.append(group)
        start += size
    groups.sort(key=lambda group: group[0])
    return tuple(groups)


def random_groups_with_sizes(
    n_channels: int,
    group_sizes: Sequence[int],
    seed: int = 0,
) -> tuple[tuple[int, ...], ...]:
    """RU: случайное разбиение с сохранением заданных размеров групп.

    Каналы случайно переставляются и нарезаются по `group_sizes`; покрытие
    всех каналов и размеры групп сохраняются. Это контроль R2: при равных
    размерах эквивалентно `random_groups`, для E3a/E3b сохраняет 1,1,3,3 и
    1,2,2,3 (в отличие от сбалансированного random_groups).
    """

    if n_channels < 1:
        raise ValueError("Нужен хотя бы один канал")
    sizes = [int(size) for size in group_sizes]
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("group_sizes должен содержать положительные размеры")
    if sum(sizes) != n_channels:
        raise ValueError(
            f"sum(group_sizes)={sum(sizes)} != n_channels={n_channels}"
        )
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n_channels)
    groups: list[tuple[int, ...]] = []
    start = 0
    for size in sizes:
        group = tuple(
            sorted(int(index) for index in permutation[start : start + size])
        )
        groups.append(group)
        start += size
    groups.sort(key=lambda group: group[0])
    return tuple(groups)


def per_channel_groups(n_channels: int) -> tuple[tuple[int, ...], ...]:
    """RU: Каждый канал — отдельная группа (K=D)."""

    if n_channels < 1:
        raise ValueError("Нужен хотя бы один канал")
    return tuple((index,) for index in range(n_channels))


def greedy_corr_groups(
    corr: np.ndarray,
    n_groups: int,
) -> tuple[tuple[int, ...], ...]:
    r"""RU: Жадное слияние кластеров, максимизирующее прирост R(g).

    На каждом шаге сливаются две группы с максимальной суммой
    \(\rho_{ij}^2\) между ними. Это детерминированная агломеративная
    аппроксимация; глобальный оптимум не гарантируется.
    """

    corr = np.asarray(corr, dtype=np.float64)
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("Ожидалась квадратная матрица корреляций")
    n_channels = corr.shape[0]
    if not 1 <= n_groups <= n_channels:
        raise ValueError(f"K должно быть в [1, {n_channels}], получено {n_groups}")

    clusters: list[list[int]] = [[index] for index in range(n_channels)]
    while len(clusters) > n_groups:
        best_gain = -1.0
        best_pair = (0, 1)
        for left in range(len(clusters) - 1):
            for right in range(left + 1, len(clusters)):
                gain = 0.0
                for i in clusters[left]:
                    for j in clusters[right]:
                        gain += float(corr[i, j] ** 2)
                if gain > best_gain + 1e-15:
                    best_gain = gain
                    best_pair = (left, right)
                elif abs(gain - best_gain) <= 1e-15 and (left, right) < best_pair:
                    best_pair = (left, right)

        left, right = best_pair
        clusters[left] = sorted(clusters[left] + clusters[right])
        del clusters[right]

    groups = tuple(tuple(group) for group in clusters)
    groups = tuple(sorted(groups, key=lambda group: group[0]))
    return groups


@dataclass(frozen=True)
class Grouping:
    """RU: Результат разбиения каналов на группы."""

    groups: tuple[tuple[int, ...], ...]
    strategy: str
    n_channels: int
    n_groups: int
    preserved_correlation: float
    total_correlation: float
    p_k: float
    expected_random_preserved: float
    channel_names: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.n_channels < 1:
            raise ValueError("n_channels должен быть > 0")
        if self.n_groups != len(self.groups):
            raise ValueError("n_groups не совпадает с числом групп")
        normalized = _normalize_groups(self.groups, self.n_channels)
        if normalized != tuple(tuple(group) for group in self.groups):
            raise ValueError("Группы должны быть отсортированы и нормализованы")
        if self.channel_names and len(self.channel_names) != self.n_channels:
            raise ValueError("Длина channel_names не совпадает с n_channels")

    @property
    def sizes(self) -> tuple[int, ...]:
        return tuple(len(group) for group in self.groups)

    @property
    def channel_indices(self) -> tuple[int, ...]:
        return tuple(sorted(index for group in self.groups for index in group))

    def to_dict(self) -> dict[str, Any]:
        return {
            "groups": [list(group) for group in self.groups],
            "strategy": self.strategy,
            "n_channels": self.n_channels,
            "n_groups": self.n_groups,
            "preserved_correlation": self.preserved_correlation,
            "total_correlation": self.total_correlation,
            "p_k": self.p_k,
            "expected_random_preserved": self.expected_random_preserved,
            "channel_names": list(self.channel_names),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Grouping":
        groups = _normalize_groups(payload["groups"], int(payload["n_channels"]))
        return cls(
            groups=groups,
            strategy=str(payload["strategy"]),
            n_channels=int(payload["n_channels"]),
            n_groups=int(payload["n_groups"]),
            preserved_correlation=float(payload["preserved_correlation"]),
            total_correlation=float(payload["total_correlation"]),
            p_k=float(payload["p_k"]),
            expected_random_preserved=float(payload["expected_random_preserved"]),
            channel_names=tuple(payload.get("channel_names", ())),
            metadata=dict(payload.get("metadata", {})),
        )


class ChannelSelector:
    """RU: Selector групп каналов; обучается только на train.

    Использование:
        selector = ChannelSelector().fit(x_train)
        grouping = selector.select(n_groups=4, strategy="corr_clusters")
        for group in grouping.groups:
            x_group = x[:, list(group)]
    """

    name = "channel_selector"
    version = "0.1.0"

    def __init__(
        self,
        channel_names: Sequence[str] | None = None,
        oracle_groups: Iterable[Iterable[int]] | None = None,
    ) -> None:
        self.channel_names = tuple(channel_names) if channel_names else ()
        self._oracle_raw = oracle_groups
        self.oracle_groups_: tuple[tuple[int, ...], ...] | None = None
        self.correlation_: np.ndarray | None = None
        self.n_channels_: int | None = None

    def fit(self, x_train: np.ndarray) -> "ChannelSelector":
        """RU: Считает корреляционную матрицу на train.

        EN: Fit the selector on the training split only.
        """

        x_train = np.asarray(x_train, dtype=np.float64)
        if x_train.ndim != 2:
            raise ValueError(f"Ожидался двумерный массив, получено {x_train.shape}")
        self.n_channels_ = int(x_train.shape[1])
        if self.channel_names and len(self.channel_names) != self.n_channels_:
            raise ValueError("Длина channel_names не совпадает с n_channels")
        self.correlation_ = correlation_matrix(x_train)
        if self._oracle_raw is not None:
            self.oracle_groups_ = _normalize_groups(
                self._oracle_raw,
                self.n_channels_,
            )
        return self

    def _require_fit(self) -> tuple[np.ndarray, int]:
        if self.correlation_ is None or self.n_channels_ is None:
            raise RuntimeError("Сначала вызовите fit()")
        return self.correlation_, self.n_channels_

    def select(
        self,
        n_groups: int,
        strategy: Strategy = "corr_clusters",
        seed: int = 0,
    ) -> Grouping:
        r"""RU: Строит разбиение каналов выбранной стратегией.

        `corr_clusters` — жадная агломерация по \(R(g)\);
        `random_groups` — случайное равномерное разбиение;
        `random_groups_sized` — случайное разбиение с размерами групп как у
        `corr_clusters` (для контроля R2, сохраняет размеры неравных блоков);
        `per_channel` — K=D;
        `oracle` — заранее заданные истинные группы;
        `monolith` — одна группа на все каналы (baseline).
        """

        corr, n_channels = self._require_fit()
        if strategy not in (
            "corr_clusters",
            "random_groups",
            "random_groups_sized",
            "per_channel",
            "oracle",
            "monolith",
        ):
            raise ValueError(f"Неизвестная стратегия: {strategy!r}")
        if not isinstance(n_groups, (int, np.integer)):
            raise ValueError("n_groups должен быть целым")
        n_groups = int(n_groups)

        if strategy == "monolith":
            if n_groups != 1:
                raise ValueError("Для monolith n_groups должен быть равен 1")
            groups = (tuple(range(n_channels)),)
        elif strategy == "per_channel":
            if n_groups != n_channels:
                raise ValueError(
                    "Для per_channel n_groups должен быть равен n_channels"
                )
            groups = per_channel_groups(n_channels)
        elif strategy == "random_groups":
            groups = random_groups(n_channels, n_groups, seed=seed)
        elif strategy == "random_groups_sized":
            reference = greedy_corr_groups(corr, n_groups)
            group_sizes = [len(group) for group in reference]
            groups = random_groups_with_sizes(
                n_channels,
                group_sizes,
                seed=seed,
            )
        elif strategy == "oracle":
            if self.oracle_groups_ is None:
                raise ValueError("oracle_groups не заданы")
            groups = self.oracle_groups_
            if n_groups != len(groups):
                raise ValueError(
                    "n_groups не совпадает с числом oracle-групп"
                )
        else:
            groups = greedy_corr_groups(corr, n_groups)

        groups = _normalize_groups(groups, n_channels)
        preserved = preserved_correlation(corr, groups)
        total = total_pair_correlation(corr)
        probability = group_pair_probability(groups)
        metadata = {
            "distance": "1 - |rho|",
            "linkage": "greedy_max_delta_R(g)",
            "seed": int(seed),
        }
        return Grouping(
            groups=groups,
            strategy=strategy,
            n_channels=n_channels,
            n_groups=len(groups),
            preserved_correlation=preserved,
            total_correlation=total,
            p_k=probability,
            expected_random_preserved=probability * total,
            channel_names=self.channel_names,
            metadata=metadata,
        )

    def fit_select(
        self,
        x_train: np.ndarray,
        n_groups: int,
        strategy: Strategy = "corr_clusters",
        seed: int = 0,
    ) -> Grouping:
        """RU: fit + select одной командой."""

        return self.fit(x_train).select(n_groups, strategy=strategy, seed=seed)

    def describe(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "version": self.version,
            "fitted": self.correlation_ is not None,
            "n_channels": self.n_channels_,
            "channel_names": list(self.channel_names),
        }

    def healthcheck(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "version": self.version,
            "status": "ok",
            "fitted": self.correlation_ is not None,
        }

    def save(self, path: str | Path) -> None:
        """RU: Сохраняет selector в JSON (без pickle)."""

        corr, n_channels = self._require_fit()
        payload = {
            "version": self.version,
            "n_channels": n_channels,
            "channel_names": list(self.channel_names),
            "oracle_groups": (
                [list(group) for group in self.oracle_groups_]
                if self.oracle_groups_ is not None
                else None
            ),
            "correlation": corr.tolist(),
        }
        Path(path).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        channel_names: Sequence[str] | None = None,
    ) -> "ChannelSelector":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        names = channel_names or payload.get("channel_names") or None
        selector = cls(
            channel_names=names,
            oracle_groups=payload.get("oracle_groups"),
        )
        selector.n_channels_ = int(payload["n_channels"])
        selector.correlation_ = np.asarray(payload["correlation"], dtype=np.float64)
        if selector.correlation_.shape != (
            selector.n_channels_,
            selector.n_channels_,
        ):
            raise ValueError("Некорректная матрица корреляций в файле")
        if selector._oracle_raw is not None:
            selector.oracle_groups_ = _normalize_groups(
                selector._oracle_raw,
                selector.n_channels_,
            )
        return selector
