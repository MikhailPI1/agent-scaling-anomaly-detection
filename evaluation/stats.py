r"""Общая парная статистика для H9/H1/H4/H8.

Функции не знают про конкретный эксперимент: на вход идут два массива
значений по seed (или другой единице усреднения).

- bootstrap percentile CI;
- Wilcoxon signed-rank;
- TOST (two one-sided tests) для эквивалентности;
- Benjamini–Hochberg;
- paired effect size \(d_z\).
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats import wilcoxon


def bootstrap_ci(
    differences: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
    percentiles: tuple[float, float] = (2.5, 97.5),
) -> tuple[float, float]:
    """RU: Перцентильный bootstrap-интервал для среднего.

    EN: Percentile bootstrap confidence interval for the mean.
    """

    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]
    if differences.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        differences,
        size=(n_boot, differences.size),
        replace=True,
    ).mean(axis=1)
    low, high = np.percentile(samples, list(percentiles))
    return float(low), float(high)


def wilcoxon_paired_p(x: np.ndarray, y: np.ndarray) -> float:
    """RU: Двусторонний p-value Wilcoxon signed-rank; NaN при вырождении."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 1:
        return float("nan")
    try:
        return float(wilcoxon(x, y).pvalue)
    except ValueError:
        return float("nan")


def tost_paired(
    x: np.ndarray,
    y: np.ndarray,
    margin: float,
) -> dict[str, float]:
    """RU: TOST для парных разностей (t-версия).

    H0: |mean(x - y)| >= margin; H1: |mean(x - y)| < margin.
    p = max(p_lower, p_upper); p < 0.05 означает, что различие больше
    margin отвергнуто. Это не доказательство точного равенства.
    """

    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        return {
            "tost_p": float("nan"),
            "tost_equivalent": float("nan"),
            "tost_margin": float(margin),
            "mean_difference": float(np.mean(d)) if n else float("nan"),
            "se": float("nan"),
            "df": float(n - 1),
        }

    mean = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    if se < 1e-12:
        return {
            "tost_p": 0.0 if abs(mean) < margin else 1.0,
            "tost_equivalent": float(abs(mean) < margin),
            "tost_margin": float(margin),
            "mean_difference": mean,
            "se": 0.0,
            "df": float(n - 1),
        }

    # H0_lower: mean <= -margin; H0_upper: mean >= +margin.
    p_lower = float(stats.t.sf((mean + margin) / se, df=n - 1))
    p_upper = float(stats.t.cdf((mean - margin) / se, df=n - 1))
    tost_p = max(p_lower, p_upper)
    return {
        "tost_p": tost_p,
        "tost_equivalent": float(tost_p < 0.05),
        "tost_margin": float(margin),
        "mean_difference": mean,
        "se": se,
        "df": float(n - 1),
    }


def bh_adjust(p_values: list[float] | np.ndarray) -> np.ndarray:
    """RU: Benjamini–Hochberg FDR; NaN сохраняются."""

    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan, dtype=float)
    finite = np.isfinite(p)
    m = int(finite.sum())
    if m == 0:
        return adjusted
    raw = p[finite]
    order = np.argsort(raw)
    ranked = raw[order]
    scaled = ranked * m / np.arange(1, m + 1)
    monotone = np.minimum.accumulate(scaled[::-1])[::-1]
    monotone = np.clip(monotone, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = monotone
    adjusted[finite] = out
    return adjusted


def paired_effect_size_dz(x: np.ndarray, y: np.ndarray) -> float:
    r"""RU: \(d_z=\overline{x-y}/s_{x-y}\)."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    d = x[valid] - y[valid]
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    if sd < 1e-12:
        return float("nan")
    return float(d.mean() / sd)


__all__ = [
    "bh_adjust",
    "bootstrap_ci",
    "paired_effect_size_dz",
    "tost_paired",
    "wilcoxon_paired_p",
]
