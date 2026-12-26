"""Анализ статьи: Q(K) по клеткам, K*, парные сравнения, N_eff, агрегаторы.

Читает `results/article/metrics_all.json` (после Kaggle) и npz со score.
Считает:
- Q(K) по event-PR-AUC (основная) и point-wise AUPRC (вторичная);
- K* и бутстрэп-интервал;
- парные сравнения K* с K=1 и K=D (Wilcoxon + BH);
- эффективное число свидетельств N_rho по score агентов;
- офлайн-агрегаторы mean/max/calibrated.

Запуск:
    python -m experiments.article.analyze_article
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

from evaluation.metrics import range_pr_auc
from experiments.common import load_config
from agents.synthetic import generate_h1_data

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "results" / "article" / "metrics_all.json"
DEFAULT_SCORES = ROOT / "kaggle" / "article" / "outputs"
DEFAULT_OUTPUT = ROOT / "results" / "article" / "analysis.json"
DEFAULT_MARKDOWN = ROOT / "results" / "article" / "analysis.md"

CELL_CONFIG = {
    "e1a_kc2": "configs/article/e1a_kc2.yaml",
    "e1b_kc4": "configs/article/e1b_kc4.yaml",
    "e1c_kc8": "configs/article/e1c_kc8.yaml",
    "e2a_b100k": "configs/article/e2a_b100k.yaml",
    "e2b_b400k": "configs/article/e2b_b400k.yaml",
    "e3a_unequal": "configs/article/e3a_unequal.yaml",
    "e3b_unequal": "configs/article/e3b_unequal.yaml",
}


def bh_adjust(p_values: list[float]) -> list[float]:
    """RU: поправка Бенджамини–Хохберга."""
    n = len(p_values)
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [1.0] * n
    running = 1.0
    for rank, index in enumerate(reversed(order), start=1):
        value = p_values[index]
        running = min(running, value * n / (n - rank + 1))
        adjusted[index] = min(1.0, running)
    return adjusted


def q_by_k(rows: list[dict], metric: str, cell: str) -> dict[int, list[float]]:
    result: dict[int, list[float]] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(value):
            continue
        result.setdefault(int(row["k"]), []).append(float(value))
    return dict(sorted(result.items()))


def bootstrap_k_star(
    values: dict[int, list[float]],
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> tuple[float, list[float]]:
    ks = sorted(values)
    arrays = {k: np.asarray(values[k], dtype=float) for k in ks}
    n = min(len(values[k]) for k in ks)
    if n == 0:
        return float("nan"), [float("nan"), float("nan")]
    peak = max(ks, key=lambda k: arrays[k].mean())
    samples = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        means = {k: arrays[k][indices].mean() for k in ks}
        samples.append(max(ks, key=lambda k: means[k]))
    return float(peak), [
        float(np.percentile(samples, 2.5)),
        float(np.percentile(samples, 97.5)),
    ]


def paired_tests(
    rows: list[dict],
    metric: str,
    cell: str,
    reference_k: int,
    k_grid: list[int],
) -> dict[str, Any]:
    by_seed: dict[int, dict[int, float]] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(value):
            continue
        by_seed.setdefault(int(row["seed"]), {})[int(row["k"])] = float(value)
    tests = []
    for k in k_grid:
        if k == reference_k:
            continue
        deltas = [
            values[k] - values[reference_k]
            for values in by_seed.values()
            if k in values and reference_k in values
        ]
        if len(deltas) < 3:
            continue
        try:
            _, p_value = wilcoxon(deltas)
        except ValueError:
            p_value = float("nan")
        tests.append(
            {
                "k": k,
                "mean_difference": float(np.mean(deltas)),
                "ci95": [
                    float(np.percentile(deltas, 2.5)),
                    float(np.percentile(deltas, 97.5)),
                ],
                "p_raw": float(p_value),
                "n": len(deltas),
            }
        )
    adjusted = bh_adjust([test["p_raw"] for test in tests])
    for test, value in zip(tests, adjusted):
        test["p_bh"] = value
    return {"reference_k": reference_k, "tests": tests}


def find_scores(scores_root: Path, cell: str, row: dict) -> Path | None:
    pattern = (
        f"seed{int(row['seed'])}_k{int(row['k'])}_"
        f"{row['strategy']}_draw{int(row['draw'])}.npz"
    )
    matches = list(scores_root.rglob(pattern))
    if not matches:
        return None
    for path in matches:
        if cell in str(path):
            return path
    return matches[0]


def neff_from_scores(
    path: Path,
) -> dict[str, float] | None:
    with np.load(path) as payload:
        if "agent_scores_test" not in payload:
            return None
        scores = np.asarray(payload["agent_scores_test"], dtype=float)
    if scores.ndim != 2 or scores.shape[0] < 2:
        return None
    finite_columns = np.isfinite(scores).all(axis=0)
    scores = scores[:, finite_columns]
    if scores.shape[1] < 2:
        return None
    correlation = np.corrcoef(scores)
    correlation = np.nan_to_num(correlation, nan=0.0)
    n_agents = correlation.shape[0]
    off_diagonal = correlation[~np.eye(n_agents, dtype=bool)]
    mean_rho = float(off_diagonal.mean()) if off_diagonal.size else 0.0
    mean_rho = max(-1.0, min(1.0, mean_rho))
    neff = n_agents / (1.0 + (n_agents - 1.0) * mean_rho)
    return {
        "n_agents": float(n_agents),
        "mean_rho": mean_rho,
        "neff": float(neff),
        "ceiling": float(1.0 / mean_rho) if mean_rho > 1e-6 else float("inf"),
    }


def aggregation_variants(
    path: Path,
    config_path: Path,
    seed: int,
    threshold: float,
) -> dict[str, float] | None:
    with np.load(path) as payload:
        if "agent_scores_test" not in payload:
            return None
        test_scores = np.asarray(payload["agent_scores_test"], dtype=float)
        validation_scores = (
            np.asarray(payload["agent_scores_validation"], dtype=float)
            if "agent_scores_validation" in payload
            else None
        )
    data = generate_h1_data(load_config(config_path), seed)
    y_test = np.asarray(data["test"]["y"])
    if len(y_test) != test_scores.shape[1]:
        return None

    mean_score = np.nanmean(test_scores, axis=0)
    max_score = np.nanmax(test_scores, axis=0)
    variants = {
        "mean": range_pr_auc(y_test, mean_score),
        "max": range_pr_auc(y_test, max_score),
    }
    if validation_scores is not None:
        mean = np.nanmean(validation_scores, axis=1, keepdims=True)
        std = np.nanstd(validation_scores, axis=1, keepdims=True)
        std[std < 1e-9] = 1.0
        calibrated = (test_scores - mean) / std
        variants["calibrated_mean"] = range_pr_auc(
            y_test, np.nanmean(calibrated, axis=0)
        )
    return variants


def analyze_cell(
    rows: list[dict],
    cell: str,
    metric: str,
    scores_root: Path,
    n_boot: int,
) -> dict[str, Any]:
    values = q_by_k(rows, metric, cell)
    if not values:
        return {"cell": cell, "status": "no data"}
    k_grid = sorted(values)
    peak, ci = bootstrap_k_star(values, np.random.default_rng(13), n_boot=n_boot)
    means = {k: float(np.mean(values[k])) for k in k_grid}
    best_k = int(max(means, key=means.get))

    neff: dict[int, list[dict[str, float]]] = {}
    variants: dict[int, list[dict[str, float]]] = {}
    config_path = ROOT / CELL_CONFIG.get(cell, "")
    for row in rows:
        if row.get("cell") != cell:
            continue
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        path = find_scores(scores_root, cell, row)
        if path is None:
            continue
        stats = neff_from_scores(path)
        if stats is not None:
            neff.setdefault(int(row["k"]), []).append(stats)
        if config_path.exists():
            variant = aggregation_variants(
                path, config_path, int(row["seed"]), float(row.get("threshold", 0))
            )
            if variant is not None:
                variants.setdefault(int(row["k"]), []).append(variant)

    neff_summary = {
        str(k): {
            "mean_rho": float(np.mean([item["mean_rho"] for item in items])),
            "neff": float(np.mean([item["neff"] for item in items])),
            "ceiling": float(np.mean([item["ceiling"] for item in items])),
            "n": len(items),
        }
        for k, items in sorted(neff.items())
    }
    variant_summary = {
        str(k): {
            name: float(np.mean([item[name] for item in items if name in item]))
            for name in ("mean", "max", "calibrated_mean")
            if any(name in item for item in items)
        }
        for k, items in sorted(variants.items())
    }

    return {
        "cell": cell,
        "metric": metric,
        "q_by_k": {str(k): means[k] for k in k_grid},
        "std_by_k": {
            str(k): float(np.std(values[k], ddof=1)) if len(values[k]) > 1 else 0.0
            for k in k_grid
        },
        "n_by_k": {str(k): len(values[k]) for k in k_grid},
        "best_k": best_k,
        "best_q": means[best_k],
        "bootstrap_k": peak,
        "bootstrap_ci95": ci,
        "paired_vs_best": paired_tests(rows, metric, cell, best_k, k_grid),
        "paired_vs_monolith": paired_tests(rows, metric, cell, 1, k_grid),
        "neff": neff_summary,
        "aggregation": variant_summary,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Анализ статьи: Q(K), K*, механизмы",
        "",
        f"> Основная метрика: `{payload['metric']}`. Источник: "
        "`results/article/metrics_all.json`.",
        "",
    ]
    for cell in payload["cells"]:
        if cell.get("status") == "no data":
            lines.append(f"## {cell['cell']}\n\nнет данных.\n")
            continue
        lines += [
            f"## {cell['cell']}",
            "",
            f"K* = **{cell['best_k']}**, Q = {cell['best_q']:.4f}, "
            f"бутстрэп 95% интервал argmax = [{cell['bootstrap_ci95'][0]:.1f}; "
            f"{cell['bootstrap_ci95'][1]:.1f}].",
            "",
            "| K | Q(K) | std | n |",
            "|---:|---:|---:|---:|",
        ]
        for k, value in cell["q_by_k"].items():
            lines.append(
                f"| {k} | {value:.4f} | {cell['std_by_k'][k]:.4f} | "
                f"{cell['n_by_k'][k]} |"
            )
        if cell["neff"]:
            lines += [
                "",
                "| K | mean rho | N_rho | потолок 1/rho |",
                "|---:|---:|---:|---:|",
            ]
            for k, item in cell["neff"].items():
                lines.append(
                    f"| {k} | {item['mean_rho']:.3f} | {item['neff']:.2f} | "
                    f"{item['ceiling']:.2f} |"
                )
        if cell["aggregation"]:
            lines += [
                "",
                "| K | mean | max | calibrated mean |",
                "|---:|---:|---:|---:|",
            ]
            for k, item in cell["aggregation"].items():
                lines.append(
                    f"| {k} | {item.get('mean', float('nan')):.4f} | "
                    f"{item.get('max', float('nan')):.4f} | "
                    f"{item.get('calibrated_mean', float('nan')):.4f} |"
                )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--scores-root", default=str(DEFAULT_SCORES))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--metric", default="range_auprc")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    rows = payload.get("results", [])
    cells = payload.get("cells") or sorted({row.get("cell") for row in rows})

    result = {
        "metric": args.metric,
        "cells": [
            analyze_cell(
                rows,
                str(cell),
                args.metric,
                Path(args.scores_root),
                args.n_boot,
            )
            for cell in cells
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(result, Path(args.markdown))
    print(f"сохранено: {output}")


if __name__ == "__main__":
    main()
