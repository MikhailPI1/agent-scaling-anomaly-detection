"""Пересчёт основных кривых Q(K) с весами по числу каналов.

Офлайн-анализ по сохранённым ``agent_scores_*`` из Kaggle-выходов: для каждой
строки основного протокола сравниваются
- равные веса агентов ``1/K``;
- веса по числу каналов ``d_k / D``.

Запуск:
    python -m experiments.article.analyze_channel_weighted
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.synthetic import generate_h1_data
from evaluation.metrics import range_pr_auc
from experiments.article._common import (
    load_rows,
    paired_difference_stats,
    weighted_agent_score,
)
from experiments.common import load_config

ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "results" / "article" / "metrics_all.json"
OUTPUTS = ROOT / "kaggle" / "article" / "outputs"
OUT_DIR = ROOT / "results" / "article" / "channel_weighted"

CELL_SLUGS = {
    "e1a_kc2": "article-e1a-kc2",
    "e1b_kc4": "article-e1b-kc4",
    "e1c_kc8": "article-e1c-kc8",
    "e2a_b100k": "article-e2a-b100k",
    "e2b_b400k": "article-e2b-b400k",
    "e3a_unequal": "article-e3a-unequal",
    "e3b_unequal": "article-e3b-unequal",
}
KC = {
    "e1a_kc2": 2,
    "e1b_kc4": 4,
    "e1c_kc8": 8,
    "e2a_b100k": 4,
    "e2b_b400k": 4,
    "e3a_unequal": 4,
    "e3b_unequal": 4,
}

_DATA_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def config_path(cell: str) -> Path:
    return ROOT / "configs" / "article" / f"{cell}.yaml"


def score_path(cell: str, row: dict[str, Any]) -> Path:
    slug = CELL_SLUGS[cell]
    name = (
        f"seed{int(row['seed'])}_k{int(row['k'])}_"
        f"{row['strategy']}_draw{int(row.get('draw', 0))}.npz"
    )
    return (
        OUTPUTS
        / slug
        / "results"
        / "article"
        / cell
        / "scores"
        / name
    )


def get_data(cell: str, seed: int) -> dict[str, Any]:
    key = (cell, seed)
    if key not in _DATA_CACHE:
        _DATA_CACHE[key] = generate_h1_data(load_config(config_path(cell)), seed)
    return _DATA_CACHE[key]


def analyze_cell(
    rows: list[dict[str, Any]],
    cell: str,
) -> dict[str, Any]:
    """Считает equal/channel-weighted Q(K) по строкам corr_clusters."""

    relevant = [
        row
        for row in rows
        if row.get("cell") == cell
        and row.get("strategy", "corr_clusters") == "corr_clusters"
        and int(row.get("draw", 0)) == 0
    ]
    by_k: dict[int, dict[str, list[float]]] = {}
    missing: list[str] = []
    equal_group_ks: set[int] = set()
    group_equal_by_k: dict[int, bool] = {}
    max_sanity_diff = 0.0
    for row in relevant:
        path = score_path(cell, row)
        if not path.exists():
            missing.append(str(path))
            continue
        with np.load(path) as payload:
            agent_test = np.asarray(payload["agent_scores_test"], dtype=float)
            stored_test = (
                np.asarray(payload["score_test"], dtype=float)
                if "score_test" in payload
                else None
            )
        groups = row.get("grouping", {}).get("groups", [])
        sizes = np.asarray([len(group) for group in groups], dtype=float)
        n_agents = len(sizes)
        d_total = float(sizes.sum())
        if n_agents == 0 or d_total <= 0:
            missing.append(f"{path}: нет групп")
            continue
        if agent_test.shape[0] != n_agents:
            missing.append(f"{path}: agent_scores_test != n_agents")
            continue
        equal_weights = np.ones(n_agents, dtype=float) / n_agents
        channel_weights = sizes / d_total
        score_equal = weighted_agent_score(agent_test, equal_weights)
        if stored_test is not None:
            finite = np.isfinite(score_equal) & np.isfinite(stored_test)
            if finite.any():
                max_sanity_diff = max(
                    max_sanity_diff,
                    float(np.max(np.abs(score_equal[finite] - stored_test[finite]))),
                )
        score_channel = weighted_agent_score(agent_test, channel_weights)
        y_test = np.asarray(get_data(cell, int(row["seed"]))["test"]["y"])
        q_equal = range_pr_auc(y_test, score_equal)
        q_channel = range_pr_auc(y_test, score_channel)
        k = int(row["k"])
        by_k.setdefault(k, {"equal": [], "channel": []})
        by_k[k]["equal"].append(float(q_equal))
        by_k[k]["channel"].append(float(q_channel))
        is_equal_groups = bool(np.allclose(equal_weights, channel_weights))
        if is_equal_groups:
            equal_group_ks.add(k)
        group_equal_by_k[k] = group_equal_by_k.get(k, True) and is_equal_groups

    q_by_k: dict[str, dict[str, Any]] = {}
    best_equal = None
    best_channel = None
    for k in sorted(by_k):
        equal_vals = by_k[k]["equal"]
        channel_vals = by_k[k]["channel"]
        stats = paired_difference_stats(
            channel_vals,
            equal_vals,
            n_boot=2000,
            seed=100 + k,
        )
        mean_equal = float(np.mean(equal_vals))
        mean_channel = float(np.mean(channel_vals))
        q_by_k[str(k)] = {
            "equal": mean_equal,
            "channel": mean_channel,
            "delta": stats["delta"],
            "delta_ci95": stats["ci95"],
            "p": stats["p"],
            "n": len(equal_vals),
            "groups_equal": bool(group_equal_by_k.get(k, False)),
        }
    if q_by_k:
        best_equal = max(q_by_k, key=lambda key: q_by_k[key]["equal"])
        best_channel = max(q_by_k, key=lambda key: q_by_k[key]["channel"])
    return {
        "k_c": KC.get(cell),
        "n_rows": len(relevant),
        "n_used": sum(item["n"] for item in q_by_k.values()),
        "missing": missing,
        "groups_equal_ks": sorted(equal_group_ks),
        "max_equal_score_abs_diff": max_sanity_diff,
        "q_by_k": q_by_k,
        "best_k_equal": int(best_equal) if best_equal is not None else None,
        "best_k_channel": int(best_channel) if best_channel is not None else None,
    }


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Веса по числу каналов на основных кривых Q(K)",
        "",
        "| Клетка | K | равные веса | веса d_k/D | Δ (канал − равные) | 95% ДИ Δ | p | n |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for cell, info in payload["cells"].items():
        for k, item in info["q_by_k"].items():
            ci = item["delta_ci95"]
            lines.append(
                f"| {cell} | {k} | {item['equal']:.4f} | {item['channel']:.4f} | "
                f"{item['delta']:+.4f} | [{ci[0]:+.4f}; {ci[1]:+.4f}] | "
                f"{item['p']:.4f} | {item['n']} |"
            )
        if info.get("missing"):
            lines.append(
                f"| {cell} | — | нет score: {len(info['missing'])} файлов | | | | | |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main", default=str(MAIN))
    parser.add_argument("--output-dir", default=str(OUT_DIR))
    parser.add_argument("--cells", default="all")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    rows = load_rows(Path(args.main))
    if args.cells == "all":
        cells = sorted(CELL_SLUGS)
    else:
        cells = [item.strip() for item in args.cells.split(",") if item.strip()]
    result = {
        "metric": "range_auprc",
        "cells": {cell: analyze_cell(rows, cell) for cell in cells},
    }
    missing_total = sum(len(info["missing"]) for info in result["cells"].values())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "summary.json"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_markdown(result, out_dir / "summary.md")
    print(f"сохранено: {json_path}; пропущено файлов score: {missing_total}")
    if missing_total and not args.allow_missing:
        raise SystemExit(
            "Неполные score-файлы: запуск остановлен (используйте "
            "--allow-missing только для диагностики)."
        )


if __name__ == "__main__":
    main()
