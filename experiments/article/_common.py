"""Общие вспомогательные функции для offline-анализа статьи.

Здесь живут загрузка строк метрик, описательная статистика и парные
сравнения, чтобы analysis-скрипты не дублировали их с разной семантикой.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.metrics import range_pr_auc
from evaluation.stats import bootstrap_ci


def load_rows(path: Path, *, missing_ok: bool = False) -> list[dict[str, Any]]:
    """RU: Читает ``results`` из JSON; поддерживает вложенный формат ``cells``."""
    if not path.exists():
        if missing_ok:
            return []
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "results" in payload:
        return list(payload["results"])
    rows: list[dict[str, Any]] = []
    for item in payload.get("cells", []):
        rows.extend(item.get("results", []))
    return rows


def weighted_agent_score(
    agent_scores: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """RU: Взвешенное среднее score агентов по времени с учётом NaN.

    ``agent_scores`` имеет форму (n_agents, n_steps), ``weights`` — (n_agents,).
    В каждый момент времени учитываются только конечные score; если ни одного
    нет, результат NaN.
    """

    values = np.asarray(agent_scores, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if values.ndim != 2:
        raise ValueError("agent_scores должен быть двумерным")
    if weight.shape != (values.shape[0],):
        raise ValueError("weights должен иметь длину n_agents")
    valid = np.isfinite(values)
    weighted = np.where(valid, values * weight[:, None], 0.0)
    denom = np.where(valid, weight[:, None], 0.0).sum(axis=0)
    result = np.full(values.shape[1], np.nan, dtype=float)
    present = denom > 0
    result[present] = weighted.sum(axis=0)[present] / denom[present]
    return result


def mean_std(values: list[float]) -> tuple[float, float]:
    """RU: Среднее и выборочное СКО (ddof=1) по конечным значениям."""
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if array.size == 0:
        return float("nan"), float("nan")
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return float(array.mean()), std


def paired_difference_stats(
    left: list[float],
    right: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 0,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """RU: Парная разность, bootstrap-CI среднего и двусторонний Wilcoxon.

    Возвращает ключи ``n``, ``delta``, ``ci95``, ``p``. Для полностью
    нулевых разностей p=1.0; вырожденный Wilcoxon даёт NaN.
    """
    x = np.asarray(left, dtype=float)
    y = np.asarray(right, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    differences = x[mask] - y[mask]
    if differences.size == 0:
        return {
            "n": 0,
            "delta": float("nan"),
            "ci95": [float("nan"), float("nan")],
            "p": float("nan"),
        }
    if np.all(np.abs(differences) < atol):
        p_value = 1.0
    else:
        try:
            p_value = float(wilcoxon(differences).pvalue)
        except ValueError:
            p_value = float("nan")
    ci = bootstrap_ci(differences, n_boot=n_boot, seed=seed)
    return {
        "n": int(differences.size),
        "delta": float(differences.mean()),
        "ci95": [float(ci[0]), float(ci[1])],
        "p": p_value,
    }


def masked_type_ap(
    score: np.ndarray,
    events: list[dict[str, Any]],
    kind: str,
) -> float:
    """RU: AP для аномалий одного типа при маскировании чужих событий.

    Точки других типов событий исключаются из оценки, чтобы метрика типа не
    зависела от качества детектора на остальных типах.
    """
    score = np.asarray(score, dtype=float)
    n = len(score)
    covered = np.zeros(n, dtype=bool)
    positive = np.zeros(n, dtype=bool)
    for event in events:
        start = max(int(event["start"]), 0)
        stop = min(int(event["stop"]), n)
        if stop <= start:
            continue
        covered[start:stop] = True
        if str(event.get("type")) == kind:
            positive[start:stop] = True
    selected = (positive | ~covered) & np.isfinite(score)
    if not positive[selected].any():
        return float("nan")
    return range_pr_auc(positive[selected], score[selected])
