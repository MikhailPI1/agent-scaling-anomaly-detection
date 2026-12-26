"""RU: анализ сравнения CCM-TAD с КГАВБ (два уровня)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = ROOT / "CCM-TAD" / "results" / "metrics_all.json"
DEFAULT_OURS = ROOT / "results" / "article" / "metrics_all.json"
OUR_TIMING = ROOT / "results" / "article" / "timing_same_gpu.json"
DEFAULT_OUTPUT = ROOT / "CCM-TAD" / "results" / "analysis.json"
DEFAULT_MARKDOWN = ROOT / "CCM-TAD" / "results" / "analysis.md"

CELL_KC = {"e1a_kc2": 2, "e1b_kc4": 4, "e1c_kc8": 8}


def bh_adjust(p_values: list[float]) -> list[float]:
    n = len(p_values)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: p_values[i])
    adjusted = [1.0] * n
    running = 1.0
    for rank, index in enumerate(reversed(order), start=1):
        value = p_values[index]
        running = min(running, value * n / (n - rank + 1))
        adjusted[index] = min(1.0, running)
    return adjusted


def safe_wilcoxon(deltas: list[float]) -> float:
    if len(deltas) < 3:
        return float("nan")
    if all(abs(v) < 1e-12 for v in deltas):
        return 1.0
    try:
        _, p_value = wilcoxon(deltas)
    except ValueError:
        return float("nan")
    return float(p_value)


def bootstrap_mean_ci(
    values: list[float],
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> list[float]:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        return [float("nan"), float("nan")]
    indices = rng.integers(0, len(array), size=(n_boot, len(array)))
    means = array[indices].mean(axis=1)
    return [
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    ]


def q_by_cluster(
    rows: list[dict[str, Any]],
    cell: str,
    metric: str,
) -> dict[int, list[float]]:
    result: dict[int, list[float]] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(value):
            continue
        result.setdefault(int(row["n_clusters"]), []).append(float(value))
    return dict(sorted(result.items()))


def bootstrap_best_m(
    values: dict[int, list[float]],
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> tuple[int, list[int]]:
    ms = sorted(values)
    arrays = {m: np.asarray(values[m], dtype=float) for m in ms}
    n = min(len(values[m]) for m in ms)
    if n == 0:
        return -1, [-1, -1]
    peak = max(ms, key=lambda m: arrays[m].mean())
    samples: list[int] = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        means = {m: arrays[m][indices].mean() for m in ms}
        samples.append(max(ms, key=lambda m: means[m]))
    return int(peak), [
        int(np.percentile(samples, 2.5)),
        int(np.percentile(samples, 97.5)),
    ]


def paired_grid_tests(
    rows: list[dict[str, Any]],
    cell: str,
    metric: str,
    reference_m: int,
    m_grid: list[int],
) -> list[dict[str, Any]]:
    by_seed: dict[int, dict[int, float]] = {}
    for row in rows:
        if row.get("cell") != cell:
            continue
        value = row.get("test", {}).get(metric)
        if value is None or not np.isfinite(value):
            continue
        by_seed.setdefault(int(row["seed"]), {})[
            int(row["n_clusters"])
        ] = float(value)
    tests: list[dict[str, Any]] = []
    for m in m_grid:
        if m == reference_m:
            continue
        deltas = [
            values[m] - values[reference_m]
            for values in by_seed.values()
            if m in values and reference_m in values
        ]
        if len(deltas) < 3:
            continue
        tests.append(
            {
                "m": m,
                "mean_difference": float(np.mean(deltas)),
                "ci95_bootstrap": bootstrap_mean_ci(
                    deltas, np.random.default_rng(17)
                ),
                "p_raw": safe_wilcoxon(deltas),
                "n": len(deltas),
            }
        )
    adjusted = bh_adjust([test["p_raw"] for test in tests])
    for test, value in zip(tests, adjusted):
        test["p_bh"] = value
    return tests


def extract_ours(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, int], dict[int, float]]:
    result: dict[tuple[str, int], dict[int, float]] = {}
    for row in rows:
        cell = row.get("cell")
        if cell not in CELL_KC:
            continue
        if row.get("strategy") != "corr_clusters":
            continue
        if int(row.get("draw", 0)) != 0:
            continue
        if int(row.get("k", 0)) != CELL_KC[cell]:
            continue
        for metric in ("range_auprc", "auprc", "roc_auc", "event_f1"):
            value = row.get("test", {}).get(metric)
            if value is not None and np.isfinite(value):
                result.setdefault((cell, metric), {})[
                    int(row["seed"])
                ] = float(value)
    return result


def compare_with_ours(
    ccm_rows: list[dict[str, Any]],
    ours: dict[tuple[str, int], dict[int, float]],
) -> dict[str, Any]:
    by_cell: dict[str, Any] = {}
    for cell, kc in CELL_KC.items():
        ccm_seed: dict[int, dict[str, float]] = {}
        for row in ccm_rows:
            if row.get("cell") != cell:
                continue
            if int(row.get("n_clusters", 0)) != kc:
                continue
            ccm_seed[int(row["seed"])] = {
                metric: float(row["test"].get(metric, float("nan")))
                for metric in ("range_auprc", "auprc", "roc_auc", "event_f1")
            }
        metrics_result: dict[str, Any] = {}
        for metric in ("range_auprc", "auprc", "roc_auc", "event_f1"):
            our_seed = ours.get((cell, metric), {})
            common = sorted(set(our_seed) & set(ccm_seed))
            if not common:
                continue
            our_values = [our_seed[s] for s in common]
            ccm_values = [ccm_seed[s][metric] for s in common]
            differences = [
                c - o for c, o in zip(ccm_values, our_values)
            ]
            metrics_result[metric] = {
                "n": len(common),
                "our_mean": float(np.mean(our_values)),
                "our_std": float(np.std(our_values, ddof=1))
                if len(common) > 1
                else 0.0,
                "ccm_mean": float(np.mean(ccm_values)),
                "ccm_std": float(np.std(ccm_values, ddof=1))
                if len(common) > 1
                else 0.0,
                "difference_ccm_minus_our": float(np.mean(differences)),
                "difference_ci95_bootstrap": bootstrap_mean_ci(
                    differences, np.random.default_rng(23)
                ),
                "p_wilcoxon": safe_wilcoxon(differences),
                "seeds": common,
            }
        by_cell[cell] = {"Kc": kc, "metrics": metrics_result}
    for metric in ("range_auprc", "auprc", "roc_auc", "event_f1"):
        cells_with = [
            cell
            for cell in sorted(by_cell)
            if metric in by_cell[cell]["metrics"]
        ]
        p_values = [
            by_cell[cell]["metrics"][metric]["p_wilcoxon"]
            for cell in cells_with
        ]
        adjusted = bh_adjust(p_values)
        for cell, p_bh in zip(cells_with, adjusted):
            by_cell[cell]["metrics"][metric]["p_bh_across_cells"] = p_bh
    return by_cell


def compare_cost(
    ccm_rows: list[dict[str, Any]],
    ours_rows: list[dict[str, Any]],
    timing_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    timing = {
        str(row["cell"]): row
        for row in timing_rows
        if "cell" in row and "kgawb_fit_median" in row
    }
    cost: dict[str, Any] = {}
    for cell, kc in CELL_KC.items():
        our_subset = [
            row
            for row in ours_rows
            if row.get("cell") == cell
            and row.get("strategy") == "corr_clusters"
            and int(row.get("draw", 0)) == 0
            and int(row.get("k", 0)) == kc
        ]
        ccm_subset = [
            row
            for row in ccm_rows
            if row.get("cell") == cell
            and int(row.get("n_clusters", 0)) == kc
        ]
        measured = timing.get(cell, {})
        cost[cell] = {
            "Kc": kc,
            "our_params": float(
                np.mean([row["budget"]["total_parameters"] for row in our_subset])
            )
            if our_subset
            else float("nan"),
            "ccm_params": float(
                np.mean([row["params"] for row in ccm_subset])
            )
            if ccm_subset
            else float("nan"),
            "our_fit_seconds_gpu": float(
                measured.get("kgawb_fit_median", float("nan"))
            ),
            "ccm_fit_seconds_gpu": float(
                measured.get("ccm_fit_median", float("nan"))
            ),
            "our_inference_seconds_per_1000_test": float(
                measured.get("kgawb_inference_seconds_per_1000", float("nan"))
            ),
            "ccm_inference_seconds_per_1000": float(
                measured.get("ccm_inference_seconds_per_1000", float("nan"))
            ),
        }
    return cost


def analyze_cell(
    rows: list[dict[str, Any]],
    cell: str,
    metric: str,
    n_boot: int,
) -> dict[str, Any]:
    values = q_by_cluster(rows, cell, metric)
    if not values:
        return {"cell": cell, "status": "no data"}
    m_grid = sorted(values)
    means = {m: float(np.mean(values[m])) for m in m_grid}
    best_m = int(max(means, key=means.get))
    peak, ci = bootstrap_best_m(
        values, np.random.default_rng(13), n_boot=n_boot
    )
    ari_values = [
        float(row["cluster_ari_vs_true"])
        for row in rows
        if row.get("cell") == cell
        and int(row.get("n_clusters", 0)) == CELL_KC[cell]
    ]
    params_by_m = {}
    for m in m_grid:
        subset = [
            row
            for row in rows
            if row.get("cell") == cell
            and int(row.get("n_clusters", 0)) == m
        ]
        params_by_m[str(m)] = {
            "mean_params": float(np.mean([r["params"] for r in subset]))
            if subset
            else float("nan"),
            "mean_d_model": float(np.mean([r["d_model"] for r in subset]))
            if subset
            else float("nan"),
            "mean_fit_seconds": float(
                np.mean([r["fit_seconds"] for r in subset])
            )
            if subset
            else float("nan"),
            "mean_inference_seconds_per_1000": float(
                np.mean([r["inference_seconds_per_1000"] for r in subset])
            )
            if subset
            else float("nan"),
        }
    cell_rows = [row for row in rows if row.get("cell") == cell]
    event_values = [
        float(row["test"]["range_auprc"])
        for row in cell_rows
        if row.get("test", {}).get("range_auprc") is not None
    ]
    params = [float(row["params"]) for row in cell_rows]
    slacks = [float(row.get("budget_slack_fraction", float("nan"))) for row in cell_rows]
    return {
        "cell": cell,
        "metric": metric,
        "Kc": CELL_KC[cell],
        "integrity": {
            "n_rows": len(cell_rows),
            "n_seeds": len({int(row["seed"]) for row in cell_rows}),
            "m_grid": m_grid,
            "params_min": float(min(params)) if params else float("nan"),
            "params_max": float(max(params)) if params else float("nan"),
            "max_budget_slack_fraction": float(np.nanmax(slacks))
            if slacks
            else float("nan"),
            "all_range_auprc_finite": bool(
                len(event_values) == len(cell_rows)
                and all(np.isfinite(event_values))
            ),
        },
        "q_by_m": {str(m): means[m] for m in m_grid},
        "std_by_m": {
            str(m): float(np.std(values[m], ddof=1))
            if len(values[m]) > 1
            else 0.0
            for m in m_grid
        },
        "n_by_m": {str(m): len(values[m]) for m in m_grid},
        "best_m": best_m,
        "best_q": means[best_m],
        "best_m_equals_kc": bool(best_m == CELL_KC[cell]),
        "bootstrap_m": peak,
        "bootstrap_ci95": ci,
        "paired_vs_best": paired_grid_tests(
            rows, cell, metric, best_m, m_grid
        ),
        "paired_vs_monolith": paired_grid_tests(
            rows, cell, metric, 1, m_grid
        ),
        "cluster_ari_at_kc": {
            "mean": float(np.mean(ari_values)) if ari_values else float("nan"),
            "min": float(np.min(ari_values)) if ari_values else float("nan"),
            "n": len(ari_values),
        },
        "by_m": params_by_m,
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "results" in payload:
        return list(payload["results"])
    rows: list[dict[str, Any]] = []
    for item in payload.get("cells", []):
        rows.extend(item.get("results", []))
    return rows


def write_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# CCM-TAD: проверка двух уровней",
        "",
        f"> Основная метрика: `{payload['metric']}`. Источник: "
        "`CCM-TAD/results/metrics_all.json`; сравнение с КГАВБ — "
        "`results/article/metrics_all.json`.",
        "",
    ]
    for cell in payload["cells"]:
        if cell.get("status") == "no data":
            lines.append(f"## {cell['cell']}\n\nнет данных.\n")
            continue
        lines += [
            f"## {cell['cell']} (K_c={cell['Kc']})",
            "",
            f"M* = **{cell['best_m']}**, Q = {cell['best_q']:.4f}, "
            f"бутстрэп 95% CI = [{cell['bootstrap_ci95'][0]}; "
            f"{cell['bootstrap_ci95'][1]}]. "
            f"Совпадает с K_c: **{cell['best_m_equals_kc']}**. "
            f"ARI кластеризации при M=K_c: "
            f"{cell['cluster_ari_at_kc']['mean']:.3f}.",
            "",
            f"Проверка целостности: строк {cell['integrity']['n_rows']}, "
            f"зёрен {cell['integrity']['n_seeds']}, параметры "
            f"{cell['integrity']['params_min']:.0f}--"
            f"{cell['integrity']['params_max']:.0f}, максимальный недорасход "
            f"бюджета {100 * cell['integrity']['max_budget_slack_fraction']:.2f}%.",
            "",
            "| M | Q(M) | std | n | параметры | d_model | обучение, с | вывод на 1000, с |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m, value in cell["q_by_m"].items():
            info = cell["by_m"][m]
            lines.append(
                f"| {m} | {value:.4f} | {cell['std_by_m'][m]:.4f} | "
                f"{cell['n_by_m'][m]} | {info['mean_params']:.0f} | "
                f"{info['mean_d_model']:.1f} | "
                f"{info['mean_fit_seconds']:.1f} | "
                f"{info['mean_inference_seconds_per_1000']:.2f} |"
            )
        lines += ["", "Парные сравнения с M* (Уилкоксон, BH):", ""]
        lines += [
            "| M | Δ (M − M*) | 95% CI | p | p(BH) | n |",
            "|---:|---:|---|---:|---:|---:|",
        ]
        for test in cell["paired_vs_best"]:
            lines.append(
                f"| {test['m']} | {test['mean_difference']:+.4f} | "
                f"[{test['ci95_bootstrap'][0]:+.4f}; "
                f"{test['ci95_bootstrap'][1]:+.4f}] | "
                f"{test['p_raw']:.4f} | {test['p_bh']:.4f} | {test['n']} |"
            )
        lines.append("")

    lines += ["## Уровень 1: КГАВБ против CCM-TAD при M=K_c", ""]
    lines += [
        "| Клетка | метрика | КГАВБ | CCM-TAD | Δ (CCM − КГАВБ) | 95% CI | p | n |",
        "|---|---|---:|---:|---:|---|---:|---:|",
    ]
    for cell, info in payload["level1"].items():
        for metric, result in info["metrics"].items():
            lines.append(
                f"| {cell} | {metric} | {result['our_mean']:.4f} | "
                f"{result['ccm_mean']:.4f} | "
                f"{result['difference_ccm_minus_our']:+.4f} | "
                f"[{result['difference_ci95_bootstrap'][0]:+.4f}; "
                f"{result['difference_ci95_bootstrap'][1]:+.4f}] | "
                f"{result['p_wilcoxon']:.4f} | {result['n']} |"
            )
    lines.append("")
    if payload.get("cost"):
        lines += [
            "## Размер и время при M=K_c",
            "",
            "> Время обучения и вывода — медиана по 3 зёрнам на одном T4 "
            "(`timing_same_gpu.json`, 50 эпох; вывод — test 3000 точек). "
            "Параметры — среднее по 10 зёрнам. У КГАВБ обучение включает "
            "группировку/подбор бюджета, у CCM-TAD — кластеризацию/подбор "
            "бюджета; это одна и та же процедура замера.",
            "",
            "| Клетка | параметры КГАВБ | параметры CCM-TAD | обучение КГАВБ, с | обучение CCM-TAD, с | вывод КГАВБ на 1000, с | вывод CCM-TAD на 1000, с |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cell, info in payload["cost"].items():
            lines.append(
                f"| {cell} | {info['our_params']:.0f} | "
                f"{info['ccm_params']:.0f} | "
                f"{info['our_fit_seconds_gpu']:.1f} | "
                f"{info['ccm_fit_seconds_gpu']:.1f} | "
                f"{info['our_inference_seconds_per_1000_test']:.3f} | "
                f"{info['ccm_inference_seconds_per_1000']:.3f} |"
            )
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--ours", default=str(DEFAULT_OURS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--markdown", default=str(DEFAULT_MARKDOWN))
    parser.add_argument("--metric", default="range_auprc")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    rows = load_rows(Path(args.input))
    ours_rows = load_rows(Path(args.ours)) if Path(args.ours).exists() else []
    timing_rows = (
        load_rows(OUR_TIMING) if OUR_TIMING.exists() else []
    )
    cells = sorted({str(row["cell"]) for row in rows if "cell" in row})
    payload: dict[str, Any] = {
        "metric": args.metric,
        "cells": [
            analyze_cell(rows, cell, args.metric, args.n_boot)
            for cell in cells
        ],
        "level1": compare_with_ours(rows, extract_ours(ours_rows)),
        "cost": compare_cost(rows, ours_rows, timing_rows),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_markdown(payload, Path(args.markdown))
    print(f"сохранено: {output} и {args.markdown}")


if __name__ == "__main__":
    main()
