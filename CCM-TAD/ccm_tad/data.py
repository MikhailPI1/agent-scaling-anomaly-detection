"""RU: окна и масштабирование для CCM-TAD на наших синтетических клетках."""

from __future__ import annotations

import numpy as np


def fit_minmax(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RU: min/max по обучающей части для масштаба [-1, 1]."""
    x = np.asarray(x, dtype=np.float64)
    minimum = x.min(axis=0)
    maximum = x.max(axis=0)
    span = maximum - minimum
    span[span < 1e-12] = 1.0
    return minimum.astype(np.float32), span.astype(np.float32)


def transform_minmax(
    x: np.ndarray,
    minimum: np.ndarray,
    span: np.ndarray,
    clip: float = 4.0,
) -> np.ndarray:
    """RU: масштабирует и ограничивает значения, как в официальном CCM-TAD."""
    scaled = 2.0 * (np.asarray(x, dtype=np.float32) - minimum) / span - 1.0
    return np.clip(scaled, -clip, clip).astype(np.float32)


def make_prediction_windows(
    x_scaled: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """RU: окна длины L и цели — последняя точка каждого окна.

    Возвращает inputs (N, L, C) и targets (N, C). Первые L-1 точек ряда
    не имеют полного окна и в оценку не попадают (как в CCM-TAD).
    """
    x = np.asarray(x_scaled, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x_scaled должен быть (n_steps, n_channels)")
    if x.shape[0] < window_size:
        raise ValueError("Ряд короче окна")
    n = x.shape[0]
    windows = np.stack(
        [x[start : start + window_size] for start in range(n - window_size + 1)]
    )
    targets = x[window_size - 1 :]
    return windows.astype(np.float32), targets.astype(np.float32)


def make_full_windows(
    x_scaled: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """RU: окна длины L и цели — всё окно (task-matched full-window режим).

    Возвращает inputs (N, L, C) и targets (N, L, C), targets == inputs.
    """
    x = np.asarray(x_scaled, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("x_scaled должен быть (n_steps, n_channels)")
    n = x.shape[0]
    if n < window_size:
        raise ValueError("Ряд короче окна")
    windows = np.stack(
        [x[start : start + window_size] for start in range(n - window_size + 1)]
    ).astype(np.float32)
    return windows, windows.copy()


def errors_to_series_full(
    window_errors: np.ndarray,
    n_steps: int,
    window_size: int,
) -> np.ndarray:
    """RU: раскладывает ошибки полного окна (N, L) в ряд длины n_steps.

    Для каждой позиции усредняет ошибки всех покрывающих её окон (аналогично
    score_series КГАВБ); крайние точки покрыты меньшим числом окон, NaN нет.
    """
    arr = np.asarray(window_errors, dtype=np.float64)
    expected_windows = n_steps - window_size + 1
    if arr.ndim == 1 and arr.size == expected_windows * window_size:
        arr = arr.reshape(expected_windows, window_size)
    if arr.ndim != 2 or arr.shape != (expected_windows, window_size):
        raise ValueError(
            f"window_errors должны иметь форму ({expected_windows}, {window_size}), "
            f"получено {arr.shape}"
        )
    sums = np.zeros(n_steps, dtype=np.float64)
    counts = np.zeros(n_steps, dtype=np.float64)
    for row, start in enumerate(range(expected_windows)):
        stop = start + window_size
        sums[start:stop] += arr[row]
        counts[start:stop] += 1.0
    return sums / np.maximum(counts, 1.0)


def errors_to_series(
    errors: np.ndarray,
    n_steps: int,
    window_size: int,
) -> np.ndarray:
    """RU: раскладывает ошибки восстановления точек в ряд длины n_steps.

    Первые window_size-1 точек получают NaN (как в CCM-TAD), метрики их
    отбрасывают.
    """
    errors = np.asarray(errors, dtype=np.float64).ravel()
    expected = n_steps - window_size + 1
    if len(errors) != expected:
        raise ValueError(
            f"Ошибок {len(errors)}, ожидалось {expected} для n={n_steps}, "
            f"L={window_size}"
        )
    series = np.full(n_steps, np.nan, dtype=np.float64)
    series[window_size - 1 :] = errors
    return series


__all__ = [
    "errors_to_series",
    "errors_to_series_full",
    "fit_minmax",
    "make_full_windows",
    "make_prediction_windows",
    "transform_minmax",
]
