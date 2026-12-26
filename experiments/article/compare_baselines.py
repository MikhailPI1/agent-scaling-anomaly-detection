"""Сводная таблица: наш метод против внешних опорных моделей.

Читает только артефакты репозитория:
- `results/article/metrics_all.json` — метрики нашего метода;
- `results/article/baselines.json` — метрики 9 опорных моделей;
- `results/article/timing_same_gpu.json` — обучение на T4 (медиана 3 зёрен);
- `results/article/lstm_timing.json` — CPU-вывод нашего метода на 1000 точек.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BASELINES = ROOT / "results" / "article" / "baselines.json"
METRICS = ROOT / "results" / "article" / "metrics_all.json"
TIMING_GPU = ROOT / "results" / "article" / "timing_same_gpu.json"
TIMING_CPU = ROOT / "results" / "article" / "lstm_timing.json"
OUT_MD = ROOT / "results" / "article" / "comparison.md"
OUT_JSON = ROOT / "results" / "article" / "comparison.json"

CELLS = {
    "e1a_kc2": 2,
    "e1b_kc4": 4,
    "e1c_kc8": 8,
}

# В run_baselines.predict_seconds входят предсказания на validation (1500)
# и test (3000) = 4500 точек на прогон; переводим в секунды на 1000 точек.
PREDICTED_POINTS_PER_RUN_THOUSANDS = 4.5


def _load_results(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "results" in payload:
        return list(payload["results"])
    rows: list[dict[str, Any]] = []
    for item in payload.get("cells", []):
        rows.extend(item.get("results", []))
    return rows


def our_row(rows: list[dict[str, Any]], cell: str, k: int) -> dict[str, float]:
    subset = [
        row
        for row in rows
        if row.get("cell") == cell
        and int(row.get("k", 0)) == k
        and row.get("strategy", "corr_clusters") == "corr_clusters"
    ]
    return {
        "range_auprc": statistics.mean(r["test"]["range_auprc"] for r in subset),
        "auprc": statistics.mean(r["test"]["auprc"] for r in subset),
        "roc_auc": statistics.mean(r["test"]["roc_auc"] for r in subset),
        "event_f1": statistics.mean(r["test"]["event_f1"] for r in subset),
        "params": statistics.mean(
            r["budget"]["total_parameters"] for r in subset
        ),
        "n": len(subset),
    }


def main() -> None:
    baselines = _load_results(BASELINES)
    metrics = _load_results(METRICS)
    timing_gpu_rows = _load_results(TIMING_GPU) if TIMING_GPU.exists() else []
    timing_cpu_rows = _load_results(TIMING_CPU) if TIMING_CPU.exists() else []

    timing_fit = {
        str(row["cell"]): float(row["kgawb_fit_median"])
        for row in timing_gpu_rows
        if "kgawb_fit_median" in row
    }
    timing_cpu = {
        str(row["cell"]): float(row["inference_seconds_per_1000"])
        for row in timing_cpu_rows
        if "inference_seconds_per_1000" in row
    }

    lines = [
        "# Наш метод против внешних опорных моделей",
        "",
        "Наш метод: корреляционная группировка каналов при K=K_c, равный бюджет, "
        "средняя агрегация, обучение без учителя на чистых данных. "
        "Все опорные модели получают 8 статистик центрированного окна длины 50 "
        "на канал; деревья/лес/бустинг/логистическая регрессия/kNN — с учителем "
        "(метки validation, порог по OOF-предсказаниям 5 фолдов, финальная модель "
        "обучается на всей validation), изолирующий лес, PCA-реконструкция "
        "признаков и масштабированные признаки — без учителя (обучение на train). "
        "Метрика `range_auprc` — range-based PR-AUC без existence-терма (перекрытие "
        "точечных масок; см. `evaluation.metrics.range_pr_auc`).",
        "",
        "> Обучение нашего метода — медиана по 3 зёрнам на Tesla T4 "
        "(`timing_same_gpu.json`); вывод на 1000 точек — CPU-замер "
        "(`lstm_timing.json`, необученные веса, только архитектура). "
        "У опорных моделей время обучения включает 5 фолдов CV + финальное "
        "обучение (для supervised), вывод пересчитан с 4500 точек (validation OOF/test) "
        "на 1000. Размер: `params*4` для нейросетей, pickle для sklearn.",
        "",
    ]
    payload: dict[str, Any] = {"cells": {}}

    for cell, k in CELLS.items():
        ours = our_row(metrics, cell, k)
        cell_rows = [r for r in baselines if r.get("cell") == cell]
        names = sorted({r["model"] for r in cell_rows})
        lines += [
            f"## {cell} (K*={k})",
            "",
            "| метод | группа | range PR-AUC | точечная AP | событийная F-мера | "
            "обучение, с | вывод на 1000 точек, с | размер, КБ | узлы/параметры |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| **наш метод (K={k})** | без учителя | "
            f"{ours['range_auprc']:.4f} | {ours['auprc']:.4f} | "
            f"{ours['event_f1']:.4f} | "
            f"{timing_fit.get(cell, float('nan')):.1f} (T4) | "
            f"{timing_cpu.get(cell, float('nan')):.2f} (CPU) | "
            f"{ours['params'] * 4 / 1024:.1f} | {ours['params']:.0f} |",
        ]
        best_name, best_value = None, -1.0
        for name in names:
            subset = [r for r in cell_rows if r["model"] == name]
            def mean(key: str) -> float:
                values = [
                    r.get(key) for r in subset if r.get(key) is not None
                ]
                return float(statistics.mean(values)) if values else float("nan")

            value = mean("range_auprc")
            if value > best_value:
                best_value, best_name = value, name
            size_kb = mean("model_bytes") / 1024.0
            nodes = mean("n_nodes")
            extra = f"{nodes:.0f}" if nodes == nodes else ""
            predict_per_1000 = mean("predict_seconds") / PREDICTED_POINTS_PER_RUN_THOUSANDS
            lines.append(
                f"| {name} | {subset[0]['group']} | {value:.4f} | "
                f"{mean('auprc'):.4f} | {mean('event_f1'):.4f} | "
                f"{mean('fit_seconds'):.2f} (CPU) | "
                f"{predict_per_1000:.2f} (CPU) | {size_kb:.1f} | {extra} |"
            )
        lines += [
            "",
            f"Лучшая опорная модель по range PR-AUC (выбрана по test описательно): "
            f"**{best_name}** ({best_value:.4f}) против нашего "
            f"{ours['range_auprc']:.4f}.",
            "",
        ]
        payload["cells"][cell] = {
            "our": ours,
            "best_baseline": {
                "name": best_name,
                "range_auprc": best_value,
            },
            "timing": {
                "our_fit_seconds_t4_median": timing_fit.get(cell),
                "our_inference_seconds_per_1000_cpu": timing_cpu.get(cell),
            },
        }

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    OUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("saved", OUT_MD)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
