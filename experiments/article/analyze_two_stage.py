"""Проверка двухступенчатого правила выбора K по зёрнам.

Для каждого seed:
1) K_hat оценивается по обучающей части структурным критерием (силуэт);
2) на validation сравниваются K_hat и монолит K=1;
3) на test оцениваются политики always_monolith, always_split и two_stage.

Использует только сохранённые строки метрик, без переобучения сетей.
Запуск:
    python -m experiments.article.analyze_two_stage
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from experiments.article._common import (
    load_rows,
    paired_difference_stats,
)
from experiments.article.validity_vs_q import (
    cluster_labels,
    correlation_distance,
    safe_silhouette,
)
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
MAIN_METRICS = ROOT / "results" / "article" / "metrics_all.json"
R1_METRICS = ROOT / "results" / "article" / "r1_correlation" / "metrics_all.json"
OUT_DIR = ROOT / "results" / "article" / "two_stage"

MAIN_CELLS = (
    "e1a_kc2",
    "e1b_kc4",
    "e1c_kc8",
    "e2a_b100k",
    "e2b_b400k",
    "e3a_unequal",
    "e3b_unequal",
)
R1_CELLS = (
    "r1_e1b_rho005",
    "r1_e1b_rho020",
    "r1_e1b_rho040",
    "r1_e1b_rho060",
    "r1_e1b_rho070",
    "r1_e1b_rho075",
)
KC = {
    "e1a_kc2": 2,
    "e1b_kc4": 4,
    "e1c_kc8": 8,
    "e2a_b100k": 4,
    "e2b_b400k": 4,
    "e3a_unequal": 4,
    "e3b_unequal": 4,
    "r1_e1b_rho005": 4,
    "r1_e1b_rho020": 4,
    "r1_e1b_rho040": 4,
    "r1_e1b_rho060": 4,
    "r1_e1b_rho070": 4,
    "r1_e1b_rho075": 4,
}

_DATA_CACHE: dict[tuple[str, int], np.ndarray] = {}


def config_path(cell: str) -> Path:
    for folder in ("article", "experiments"):
        candidate = ROOT / "configs" / folder / f"{cell}.yaml"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Нет конфига для клетки {cell}")


def train_x(cell: str, seed: int) -> np.ndarray:
    key = (cell, seed)
    if key not in _DATA_CACHE:
        config = load_config(config_path(cell))
        data = generate_h1_data(config, seed)
        _DATA_CACHE[key] = np.asarray(data["train"]["x"], dtype=float)
    return _DATA_CACHE[key]


def silhouette_choice(
    x: np.ndarray,
    *,
    max_k: int = 8,
) -> tuple[int, dict[str, float]]:
    """Выбирает K по максимуму среднего силуэта на обучающей части."""

    n_channels = x.shape[1]
    distance = correlation_distance(x)
    scores: dict[int, float] = {}
    for k in range(2, min(max_k, n_channels - 1) + 1):
        labels = cluster_labels(distance, k)
        scores[k] = safe_silhouette(distance, labels, k)
    finite = {k: v for k, v in scores.items() if np.isfinite(v)}
    if not finite:
        return 1, {str(k): float(v) for k, v in scores.items()}
    best_k = max(finite, key=finite.get)
    return int(best_k), {str(k): float(v) for k, v in scores.items()}


def index_rows(
    rows: list[dict[str, Any]],
    metric: str,
) -> dict[tuple[str, int, int], dict[str, Any]]:
    result: dict[tuple[str, int, int], dict[str, Any]] = {}
    for row in rows:
        if row.get("strategy", "corr_clusters") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        key = (str(row["cell"]), int(row["seed"]), int(row["k"]))
        result[key] = row
    return result


def metric_value(row: dict[str, Any], split: str, metric: str) -> float:
    value = row.get(split, {}).get(metric)
    return float(value) if value is not None else float("nan")


def analyze_cell(
    cell: str,
    indexed: dict[tuple[str, int, int], dict[str, Any]],
    metric: str,
    *,
    criterion: str,
) -> dict[str, Any]:
    seeds = sorted(
        {
            seed
            for (row_cell, seed, _k) in indexed
            if row_cell == cell
        }
    )
    records: list[dict[str, Any]] = []
    missing_validation: list[str] = []
    for seed in seeds:
        k_hat, silhouette_scores = silhouette_choice(train_x(cell, seed))
        if criterion != "silhouette":
            raise ValueError(f"Неизвестный структурный критерий: {criterion}")
        mono = indexed.get((cell, seed, 1))
        split = indexed.get((cell, seed, k_hat))
        if mono is None or split is None:
            missing_validation.append(
                f"seed={seed}: нет строк для K=1 или K={k_hat}"
            )
            continue
        val_mono = metric_value(mono, "validation", metric)
        val_split = metric_value(split, "validation", metric)
        test_mono = metric_value(mono, "test", metric)
        test_split = metric_value(split, "test", metric)
        choose_split = bool(
            np.isfinite(val_split)
            and np.isfinite(val_mono)
            and val_split > val_mono
        )
        records.append(
            {
                "seed": seed,
                "k_hat": k_hat,
                "silhouette_by_k": silhouette_scores,
                "validation_monolith": val_mono,
                "validation_split": val_split,
                "test_monolith": test_mono,
                "test_split": test_split,
                "choose_split": choose_split,
                "test_two_stage": test_split if choose_split else test_mono,
            }
        )
    if not records:
        return {
            "cell": cell,
            "k_c": KC.get(cell),
            "n": 0,
            "status": "no data",
            "missing": missing_validation,
        }

    k_hat_counts = Counter(int(item["k_hat"]) for item in records)
    n = len(records)
    mono_vals = [float(item["test_monolith"]) for item in records]
    split_vals = [float(item["test_split"]) for item in records]
    two_vals = [float(item["test_two_stage"]) for item in records]
    two_vs_mono = paired_difference_stats(
        two_vals, mono_vals, n_boot=2000, seed=401
    )
    two_vs_split = paired_difference_stats(
        two_vals, split_vals, n_boot=2000, seed=402
    )
    oracle_vals = [
        max(float(item["test_monolith"]), float(item["test_split"]))
        for item in records
    ]
    return {
        "cell": cell,
        "k_c": KC.get(cell),
        "n": n,
        "criterion": criterion,
        "k_hat_counts": {str(k): int(v) for k, v in sorted(k_hat_counts.items())},
        "k_hat_equals_kc_share": float(
            sum(1 for item in records if item["k_hat"] == KC.get(cell)) / n
        ),
        "split_fraction": float(
            sum(1 for item in records if item["choose_split"]) / n
        ),
        "mean_test_monolith": float(np.mean(mono_vals)),
        "mean_test_split": float(np.mean(split_vals)),
        "mean_test_two_stage": float(np.mean(two_vals)),
        "mean_test_oracle": float(np.mean(oracle_vals)),
        "two_stage_minus_monolith": two_vs_mono,
        "two_stage_minus_split": two_vs_split,
        "missing": missing_validation,
        "records": records,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Двухступенчатое правило: K_hat по train, выбор по validation",
        "",
        "Структурный критерий выбора `K_hat` — силуэт на обучающей части;",
        "на validation сравниваются `K_hat` и `K=1` (строгое `>`), на test",
        "сравниваются `always_monolith`, `always_split` и `two_stage`.",
        "",
        "| Клетка | Kc | K_hat | split, % | монолит | split | two-stage | "
        "Δ(two−mono) [95% ДИ]; p | Δ(two−split) [95% ДИ]; p | n |",
        "|---|---:|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for cell, info in payload["cells"].items():
        if info.get("status") == "no data":
            lines.append(f"| {cell} | — | нет данных | | | | | | | |")
            continue
        kh = ", ".join(
            f"{k}:{v}" for k, v in info["k_hat_counts"].items()
        )
        dm = info["two_stage_minus_monolith"]
        ds = info["two_stage_minus_split"]
        lines.append(
            f"| {cell} | {info['k_c']} | {kh} | "
            f"{info['split_fraction'] * 100:.0f} | "
            f"{info['mean_test_monolith']:.4f} | "
            f"{info['mean_test_split']:.4f} | "
            f"{info['mean_test_two_stage']:.4f} | "
            f"{dm['delta']:+.4f} [{dm['ci95'][0]:+.4f};{dm['ci95'][1]:+.4f}]; "
            f"{dm['p']:.4f} | "
            f"{ds['delta']:+.4f} [{ds['ci95'][0]:+.4f};{ds['ci95'][1]:+.4f}]; "
            f"{ds['p']:.4f} | {info['n']} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default=str(MAIN_METRICS))
    parser.add_argument("--r1", default=str(R1_METRICS))
    parser.add_argument("--metric", default="range_auprc")
    parser.add_argument("--criterion", default="silhouette")
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    main_rows = load_rows(Path(args.main))
    r1_rows = load_rows(Path(args.r1), missing_ok=True)
    indexed = index_rows([*main_rows, *r1_rows], args.metric)
    cells = [*MAIN_CELLS, *R1_CELLS]
    result = {
        "metric": args.metric,
        "criterion": args.criterion,
        "note": (
            "Офлайн-проверка по существующим строкам метрик; новые сети не "
            "обучались. K_hat определяется силуэтом на train; выбор между "
            "K_hat и K=1 — по validation; test используется только для оценки."
        ),
        "cells": {
            cell: analyze_cell(cell, indexed, args.metric, criterion=args.criterion)
            for cell in cells
        },
    }
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(result, out_dir / "summary.md")
    print(f"сохранено: {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
