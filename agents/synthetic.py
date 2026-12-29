"""Синтетические многомерные временные ряды для экспериментов H9/H4/H8.

Генератор строит стабильный VAR(1)-процесс с синусоидальными компонентами
и добавляет аномалии трёх типов: point, contextual, collective.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from agents.data import split_series


def _stable_var_matrix(n_channels: int, rng: np.random.Generator) -> np.ndarray:
    """RU: Строит стабильную матрицу перехода VAR(1).

    EN: Build a stable VAR(1) transition matrix.
    """
    a = rng.normal(0.0, 1.0, size=(n_channels, n_channels))
    radius = max(abs(np.linalg.eigvals(a)))
    return a / max(radius, 1e-9) * 0.7


def _base_series(
    n_steps: int,
    n_channels: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """RU: Генерирует базовый VAR-ряд с сезонными компонентами.

    EN: Generate a base VAR series with seasonal components.
    """
    a = _stable_var_matrix(n_channels, rng)
    x = np.zeros((n_steps, n_channels), dtype=np.float64)
    noise = rng.normal(0.0, 0.1, size=(n_steps, n_channels))

    for t in range(1, n_steps):
        x[t] = a @ x[t - 1] + noise[t]

    time = np.arange(n_steps)
    for channel in range(n_channels):
        period = rng.uniform(20.0, 200.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        x[:, channel] += 0.5 * np.sin(2.0 * np.pi * time / period + phase)

    return x


def inject_anomalies(
    x: np.ndarray,
    rng: np.random.Generator,
    anomaly_rate: float,
    anomaly_types: Iterable[str],
    amplitude_scale: float = 1.0,
    channel_std: np.ndarray | None = None,
    event_quotas: dict[str, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """RU: Добавляет аномалии и возвращает (x, labels, events).

labels: бинарная разметка по времени, форма (n_steps,).
events: список событий с типом, каналом и интервалом.
channel_std: если задан, амплитуда считается от него (например, train),
иначе — от самого split'а.
event_quotas: если задан, вместо Bernoulli-ставки аномалий добавляется
заданное число событий каждого типа (используется для сбалансированного Q6).
Если какую-то квоту не удалось разместить, выбрасывается RuntimeError;
collective-аномалии требуют минимум 3 канала. В обычном режиме
target_points — ориентир: последнее событие может слегка его превысить.

    EN: Inject point, contextual, and collective anomalies.
    """

    x = x.copy()
    n_steps, n_channels = x.shape
    labels = np.zeros(n_steps, dtype=np.int8)
    events: list[dict[str, Any]] = []
    types = list(anomaly_types)
    allowed_types = ("point", "contextual", "collective")
    unknown = sorted({str(kind) for kind in types if kind not in allowed_types})
    if unknown:
        raise ValueError(f"Неизвестный тип аномалии: {unknown[0]!r}")
    if event_quotas is not None:
        unknown = sorted(
            {str(kind) for kind in event_quotas if kind not in allowed_types}
        )
        if unknown:
            raise ValueError(f"Неизвестный тип аномалии: {unknown[0]!r}")
    requested = set(types)
    if event_quotas is not None:
        requested.update(str(kind) for kind in event_quotas)
    if "collective" in requested and n_channels < 3:
        raise ValueError(
            "Коллективная аномалия требует минимум 3 канала, "
            f"получено {n_channels}"
        )

    if event_quotas is None and (anomaly_rate <= 0.0 or not types):
        return x, labels, events
    if event_quotas is not None and not event_quotas:
        return x, labels, events

    if channel_std is None:
        channel_std = x.std(axis=0)
    else:
        channel_std = np.asarray(channel_std, dtype=float).copy()
        if channel_std.shape != (n_channels,):
            raise ValueError(
                f"channel_std должен иметь форму ({n_channels},), "
                f"получено {channel_std.shape}"
            )
    channel_std[channel_std < 1e-9] = 1.0

    def _inject_one(kind: str) -> bool:
        if kind == "point":
            length = 1
        elif kind == "contextual":
            length = int(rng.integers(5, 16))
        elif kind == "collective":
            length = int(rng.integers(8, 21))
        else:
            return False
        if n_steps <= length + 1:
            return False
        for _attempt in range(300):
            start = int(rng.integers(1, n_steps - length))
            stop = start + length
            if labels[start:stop].any():
                continue
            channel = int(rng.integers(0, n_channels))
            if kind == "point":
                amplitude = rng.uniform(1.5, 3.0) * amplitude_scale
                sign = rng.choice([-1.0, 1.0])
                x[start, channel] += sign * amplitude * channel_std[channel]
                channels = [channel]
            elif kind == "contextual":
                amplitude = rng.uniform(1.0, 2.0) * amplitude_scale
                sign = rng.choice([-1.0, 1.0])
                x[start:stop, channel] += sign * amplitude * channel_std[channel]
                channels = [channel]
            else:
                n_group = int(rng.integers(3, min(6, n_channels) + 1))
                channels = rng.choice(
                    n_channels, size=n_group, replace=False
                ).tolist()
                amplitude = rng.uniform(0.8, 1.5) * amplitude_scale
                sign = rng.choice([-1.0, 1.0])
                for c in channels:
                    x[start:stop, c] += sign * amplitude * channel_std[c]
            labels[start:stop] = 1
            events.append(
                {
                    "type": kind,
                    "start": start,
                    "stop": stop,
                    "channels": channels,
                }
            )
            return True
        return False

    if event_quotas is not None:
        kinds: list[str] = []
        normalized_quotas: dict[str, int] = {}
        for kind, count in event_quotas.items():
            count_int = int(count)
            if count_int < 0:
                raise ValueError(
                    f"Квота для {kind!r} должна быть неотрицательной: {count}"
                )
            normalized_quotas[str(kind)] = count_int
            kinds.extend([str(kind)] * count_int)
        rng.shuffle(kinds)
        failed = 0
        for kind in kinds:
            if not _inject_one(kind):
                failed += 1
        if failed:
            actual: dict[str, int] = {}
            for event in events:
                actual[event["type"]] = actual.get(event["type"], 0) + 1
            raise RuntimeError(
                "Не удалось разместить все запрошенные аномалии: "
                f"запрошено {normalized_quotas}, размещено {actual}, "
                f"не размещено {failed}"
            )
        return x, labels, events

    target_points = max(1, int(anomaly_rate * n_steps))
    used_points = 0
    attempts = 0
    while used_points < target_points and attempts < target_points * 20:
        attempts += 1
        kind = str(rng.choice(types))
        channel = int(rng.integers(0, n_channels))

        if kind == "point":
            length = 1
        elif kind == "contextual":
            length = int(rng.integers(5, 16))
        elif kind == "collective":
            length = int(rng.integers(8, 21))
        else:
            continue

        if n_steps <= length + 1:
            break

        start = int(rng.integers(1, n_steps - length))
        stop = start + length
        if labels[start:stop].any():
            continue

        if kind == "point":
            amplitude = rng.uniform(1.5, 3.0) * amplitude_scale
            sign = rng.choice([-1.0, 1.0])
            x[start, channel] += sign * amplitude * channel_std[channel]
            channels = [channel]
        elif kind == "contextual":
            amplitude = rng.uniform(1.0, 2.0) * amplitude_scale
            sign = rng.choice([-1.0, 1.0])
            x[start:stop, channel] += sign * amplitude * channel_std[channel]
            channels = [channel]
        else:
            n_group = int(rng.integers(3, min(6, n_channels) + 1))
            channels = rng.choice(n_channels, size=n_group, replace=False).tolist()
            amplitude = rng.uniform(0.8, 1.5) * amplitude_scale
            sign = rng.choice([-1.0, 1.0])
            for c in channels:
                x[start:stop, c] += sign * amplitude * channel_std[c]

        labels[start:stop] = 1
        used_points += length
        events.append(
            {
                "type": kind,
                "start": start,
                "stop": stop,
                "channels": channels,
            }
        )

    return x, labels, events


def generate_split(
    n_steps: int,
    n_channels: int,
    seed: int,
    anomaly_rate: float = 0.0,
    anomaly_types: Iterable[str] = (),
    amplitude_scale: float = 1.0,
) -> dict[str, Any]:
    """RU: Генерирует один временной отрезок с аномалиями или без них.

    EN: Generate one data split with optional anomalies.
    """

    rng = np.random.default_rng(seed)
    x = _base_series(n_steps, n_channels, rng)
    x, y, events = inject_anomalies(
        x,
        rng,
        anomaly_rate,
        anomaly_types,
        amplitude_scale=amplitude_scale,
    )
    return {
        "x": x,
        "y": y,
        "events": events,
        "seed": seed,
    }


def generate_h9_independent_data(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """RU: Готовит train/validation/test для H9 как независимые VAR-процессы.

    Внимание: это НЕ хронологический split одного ряда. Каждый из трёх
    отрезков генерируется своим вызовом ``generate_split`` со своим seed
    (``seed``, ``seed + 1``, ``seed + 2``), поэтому получает собственную
    матрицу перехода VAR(1) и собственную случайную траекторию. Для задачи
    обнаружения аномалий с хронологическим train/validation/test используйте
    ``generate_h1_data``.

    train: только нормальные данные;
    validation/test: содержат аномалии согласно config.

    EN: Build train/validation/test as three independent VAR processes (not a
    chronological split of one series).
    """

    n_channels = int(config["n_channels"])
    anomaly_rate = float(config["anomaly_rate"])
    anomaly_scale = float(config.get("anomaly_scale", 1.0))
    anomaly_types = tuple(config.get("anomaly_types", ("point", "contextual", "collective")))

    train = generate_split(
        n_steps=int(config["n_steps_train"]),
        n_channels=n_channels,
        seed=seed,
        anomaly_rate=0.0,
        anomaly_types=(),
    )
    validation = generate_split(
        n_steps=int(config["n_steps_val"]),
        n_channels=n_channels,
        seed=seed + 1,
        anomaly_rate=anomaly_rate,
        anomaly_types=anomaly_types,
        amplitude_scale=anomaly_scale,
    )
    test = generate_split(
        n_steps=int(config["n_steps_test"]),
        n_channels=n_channels,
        seed=seed + 2,
        anomaly_rate=anomaly_rate,
        anomaly_types=anomaly_types,
        amplitude_scale=anomaly_scale,
    )

    return {
        "train": train,
        "validation": validation,
        "test": test,
        "n_channels": n_channels,
        "seed": seed,
        "split_protocol": "independent_var_processes",
    }


def _standardized_ar1(
    n_steps: int,
    phi: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """AR(1) с единичной выборочной дисперсией (та же нормировка, что у фактора)."""

    values = np.zeros(n_steps, dtype=np.float64)
    values[0] = rng.normal()
    noise = rng.normal(size=n_steps)
    for t in range(1, n_steps):
        values[t] = phi * values[t - 1] + noise[t]
    std = values.std()
    if std > 1e-12:
        return (values - values.mean()) / std
    return np.zeros_like(values)


def generate_block_series(
    n_steps: int,
    n_channels: int,
    n_groups: int,
    seed: int,
    within_corr: float = 0.8,
    phi: float = 0.9,
    group_sizes: Sequence[int] | None = None,
    noise_mode: str = "white",
) -> dict[str, Any]:
    r"""RU: Синтетика с известными корреляционными кластерами (для H1).

    Для каждого кластера \(S_k\) генерируется AR(1)-фактор
    \(Z_{k,t}=\phi Z_{k,t-1}+\eta_{k,t}\), а каналы
    \(X_{i,t}=\sqrt{\rho}Z_{k,t}+\sqrt{1-\rho}\,\varepsilon_{i,t}\).
    Корреляция внутри кластера в популяции равна \(\rho\), между кластерами — 0.

    Фактор инициализируется как \(Z_{k,0}\sim N(0,1)\), а не стационарно
    \(N(0,1/(1-\phi^2))\), и затем глобально стандартизуется по сгенерированному
    ряду. Поэтому эмпирическая корреляция внутри блока не равна \(\rho\)
    в точности: на коротких рядах отклонение имеет порядок \(O(1/\sqrt{n})\)
    (выборочный шум и переходный режим в начале), на длинных — сходится к
    \(\rho\). Это сознательно оставлено без изменения, чтобы не менять
    значения уже сохранённых прогонов H1; для проверки используется
    статистический допуск, а не точное равенство.

    ``noise_mode``:
    - ``"white"`` (по умолчанию, основной протокол): \(\varepsilon_{i,t}\) —
      белый шум; тогда временная автокорреляция канала зависит от \(\rho\);
    - ``"ar1"``: \(\varepsilon_{i,t}\) — независимый AR(1) с той же \(\phi\),
      что и общий фактор (и той же нормировкой); тогда временная
      автокорреляция каждого канала примерно \(\phi\) и не зависит от
      \(\rho\), а \(\rho\) управляет только межканальной зависимостью.

    EN: Block-correlated synthetic series with known channel groups. The AR(1)
    factor starts at N(0, 1) (not stationary) and is standardized afterwards;
    empirical within-block correlation converges to rho with O(1/sqrt(n))
    finite-sample deviation. ``noise_mode="ar1"`` makes the individual noise
    AR(1) with the same phi so temporal autocorrelation does not depend on rho.
    """

    if n_steps < 2:
        raise ValueError("n_steps должен быть >= 2")
    if n_channels < 1:
        raise ValueError("n_channels должен быть >= 1")
    if not 1 <= n_groups <= n_channels:
        raise ValueError(f"n_groups должно быть в [1, {n_channels}]")
    if not 0.0 < within_corr < 1.0:
        raise ValueError("within_corr должен быть в (0, 1)")
    if not 0.0 <= phi < 1.0:
        raise ValueError("phi должен быть в [0, 1)")
    if noise_mode not in ("white", "ar1"):
        raise ValueError(
            "noise_mode должен быть 'white' или 'ar1', "
            f"получено {noise_mode!r}"
        )

    rng = np.random.default_rng(seed)
    if group_sizes is not None:
        sizes = [int(size) for size in group_sizes]
        if any(size < 1 for size in sizes):
            raise ValueError("group_sizes должны быть >= 1")
        if sum(sizes) != n_channels:
            raise ValueError(
                f"sum(group_sizes)={sum(sizes)} != n_channels={n_channels}"
            )
        if len(sizes) != n_groups:
            raise ValueError(
                f"len(group_sizes)={len(sizes)} != n_groups={n_groups}"
            )
        groups: list[tuple[int, ...]] = []
        start = 0
        for size in sizes:
            groups.append(tuple(range(start, start + size)))
            start += size
    else:
        base, remainder = divmod(n_channels, n_groups)
        groups = []
        start = 0
        for group_index in range(n_groups):
            size = base + (1 if group_index < remainder else 0)
            groups.append(tuple(range(start, start + size)))
            start += size

    x = np.zeros((n_steps, n_channels), dtype=np.float64)
    shared_weight = float(np.sqrt(within_corr))
    noise_weight = float(np.sqrt(1.0 - within_corr))

    for group in groups:
        factor = np.zeros(n_steps, dtype=np.float64)
        factor[0] = rng.normal()
        noise = rng.normal(size=n_steps)
        for t in range(1, n_steps):
            factor[t] = phi * factor[t - 1] + noise[t]
        factor_std = factor.std()
        if factor_std > 1e-12:
            factor = (factor - factor.mean()) / factor_std
        else:
            factor = np.zeros_like(factor)
        for channel in group:
            if noise_mode == "ar1":
                channel_noise = _standardized_ar1(n_steps, phi, rng)
            else:
                channel_noise = rng.normal(size=n_steps)
            x[:, channel] = (
                shared_weight * factor
                + noise_weight * channel_noise
            )

    return {
        "x": x,
        "groups": tuple(groups),
        "n_channels": n_channels,
        "n_groups": n_groups,
        "within_corr": float(within_corr),
        "seed": seed,
        "noise_mode": noise_mode,
    }


def generate_h1_data(config: dict[str, Any], seed: int) -> dict[str, Any]:
    """RU: Block-данные для H1: train/validation/test + аномалии + events.

    Один длинный block-ряд режется хронологически; аномалии инжектируются
    только в validation/test, амплитуда считается от train std.
    `true_groups` — oracle-группировка.
    """

    n_channels = int(config["n_channels"])
    n_groups = int(config["n_groups"])
    train_size = int(config["n_steps_train"])
    validation_size = int(config["n_steps_val"])
    test_size = int(config["n_steps_test"])
    total = train_size + validation_size + test_size
    if total < 2:
        raise ValueError("Суммарная длина ряда должна быть >= 2")
    if not 1 <= n_groups <= n_channels:
        raise ValueError(f"n_groups должно быть в [1, {n_channels}]")

    block = generate_block_series(
        n_steps=total,
        n_channels=n_channels,
        n_groups=n_groups,
        seed=seed,
        within_corr=float(config.get("within_corr", 0.8)),
        phi=float(config.get("phi", 0.9)),
        group_sizes=config.get("group_sizes"),
        noise_mode=str(config.get("noise_mode", "white")),
    )
    train, validation, test = split_series(
        block["x"],
        None,
        (),
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
    )

    anomaly_rate = float(config.get("anomaly_rate", 0.03))
    anomaly_types = tuple(
        config.get("anomaly_types", ("point", "contextual", "collective"))
    )
    anomaly_scale = float(config.get("anomaly_scale", 1.0))
    anomaly_quotas = config.get("anomaly_type_quotas")
    if anomaly_quotas is not None:
        anomaly_quotas = {str(k): int(v) for k, v in dict(anomaly_quotas).items()}
    train_std = train.x.std(axis=0)

    validation_x, validation_y, validation_events = inject_anomalies(
        validation.x,
        np.random.default_rng(seed + 1),
        anomaly_rate,
        anomaly_types,
        amplitude_scale=anomaly_scale,
        channel_std=train_std,
        event_quotas=anomaly_quotas,
    )
    test_x, test_y, test_events = inject_anomalies(
        test.x,
        np.random.default_rng(seed + 2),
        anomaly_rate,
        anomaly_types,
        amplitude_scale=anomaly_scale,
        channel_std=train_std,
        event_quotas=anomaly_quotas,
    )

    return {
        "train": {
            "x": train.x,
            "y": train.y,
            "events": list(train.events),
        },
        "validation": {
            "x": validation_x,
            "y": validation_y,
            "events": validation_events,
        },
        "test": {
            "x": test_x,
            "y": test_y,
            "events": test_events,
        },
        "true_groups": block["groups"],
        "groups": block["groups"],
        "n_channels": n_channels,
        "n_groups": n_groups,
        "within_corr": float(block["within_corr"]),
        "noise_mode": block.get("noise_mode", "white"),
        "seed": seed,
    }
